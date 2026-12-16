"""Post-lock comparison on marked training dates and external fixed reference clips."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256, write_rows

from . import activity
from . import filter_metrics as stats
from . import filter_release as release
from .filter_draw import hashes, partition
from .filter_roles import ARMS, RATE, SIZE, manual, require
from .scale_source import REV, validate_path


def locate_labels(catalogue, expected, subset, roster):
    require(sha256(catalogue) == expected, "catalogue hash")
    keep = {p["source_id"]: i for i, (p, start, n) in subset.items()}
    require(len(keep) == len(subset) > 0, "DORI selection")
    human = {}
    for x in rows(catalogue):
        key = x["source_id"]
        if key not in keep:
            continue
        i = keep[key]
        s = roster[i]
        require(
            x["sha256"] == s["source_sha"]
            and x["hydrophone_id"] == s["station"]
            and x["revision"] == s["revision"] == REV
            and x["recording_start_utc"][:10] == s["day"]
            and x["path_in_source"].startswith("train_")
            and s["role"] == "candidate",
            "catalogue row",
        )
        require(i not in human or x["annotations"] == human[i], "ambiguous annotations")
        human[i] = x["annotations"]
    require(human.keys() == subset.keys(), "catalogue missing")
    return human


def parent_stats(p, annotations, frame, roots, record, where):
    path = Path(p["receipt"])
    validate_path(path, "receipts")
    require(sha256(path) == p["receipt_hash"], "receipt changed")
    src = read(path)
    require(
        src["full_decode_verified"]
        and src["sample_rate_hz"] == RATE
        and src["source_sha256"] == p["source_sha"]
        and src["source"]["source_id"] == p["source_id"]
        and len(src["segments"]) == p["n"]
        and [src["segments"][j]["start_frame"] for j in p["slots"]] == p["frames"],
        "origin",
    )
    samples = int(src["decoded_frames"])
    require((frame + SIZE <= samples).all(), "past end")
    spans, bad = manual(annotations, samples / RATE)
    y, full = stats.duration(frame, spans)
    z = np.empty((len(where), 6), np.float32)
    digest = np.empty(len(where), dtype="V32")
    for j, x in release.decoded(roots, record, where):
        ha, ok = hashes(x)
        require(ok.all(), "constant window")
        digest[j : j + len(x)] = ha
        z[j : j + len(x)] = activity.features(x, sr=RATE)
    return z, digest, y, full, bad


def controls(groups, z, windows, limits):
    total = len(groups)
    prob = np.full(total, np.nan)
    ranks = np.empty((total, 2))
    quota = {s["group"]: s for s in limits}
    sets = partition(groups, np.arange(total))
    for g, v in sets.items():
        a = quota[g]
        require(a["n"] == len(v), "mixed stratum")
        prob[v] = a["fraction"]
        ranks[v, 0] = z[v, 0]
        ranks[v, 1] = activity.normalize(z[v, :5]) @ np.array([0.1, 0.1, 0.3, 0.25, 0.25])
    ranks[z[:, 5] > 0, 1] = -5.0
    require(np.isfinite(ranks).all() and np.isfinite(prob).all(), "heuristic coverage")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2027, 2])))
    masks = {s: np.zeros(total, bool) for s in ("rms", "activity")}
    for g in sorted(sets, key=lambda k: quota[k]["stratum"]):
        v = sets[g]
        tie = rng.permutation(v)
        target = quota[g]["k"]
        for s in ARMS:
            require(int(windows[s][v].sum()) == target, "unequal quota")
        for col, mask in enumerate(masks.values()):
            selected = tie[np.argsort(-ranks[tie, col], kind="stable")][:target]
            mask[selected] = True
    return masks, prob, ranks


def audit_dori(
    root, roles, roster, extra, groups, index, dig, arms, limits, roots, records, addresses, out
):
    subset = {
        i: v
        for i, v in extra.items()
        if roster[i]["family"] == "dori_onc" and (groups[v[1] : v[1] + v[2]] >= 0).any()
    }
    manual_rows = locate_labels(root, roles["manual"], subset, roster)
    use = np.isin(index["parent"], list(subset)) & (groups >= 0)
    slots = np.flatnonzero(use)
    target = np.flatnonzero(
        np.array([p["family"] == "dori_onc" for p in roster])[index["parent"]] & (groups >= 0)
    )
    require(np.array_equal(slots, target), "wrong sources")
    bad = 0
    z = np.empty((len(slots), 6), np.float32)
    marks = np.empty((len(slots), len(stats.TAXA)), np.int32)
    full = np.empty(marks.shape, bool)

    def work(i):
        p, k, n = subset[i]
        idx = np.flatnonzero(use[k : k + n]) + k
        r = parent_stats(p, manual_rows[i], index["frame"][idx], roots, records[i], addresses[idx])
        return idx, r

    last = time.monotonic()
    count = 0
    with ThreadPoolExecutor(2) as executor:
        for j, (idx, (features, h, y, f, a)) in enumerate(executor.map(work, subset), 1):
            require(np.array_equal(h, dig[idx]), "packed PCM")
            loc = np.searchsorted(slots, idx)
            z[loc], marks[loc], full[loc] = features, y, f
            bad += int(a)
            count += len(idx)
            if time.monotonic() - last >= 55:
                log("post_lock", done=j, total=len(subset), windows=count, errors=0)
                last = time.monotonic()
    require(count == len(slots) > 0, "audit coverage")
    picks = {s: np.isin(slots, ids) for s, ids in arms.items()}
    cheap, prob, ranks = controls(groups[slots], z, picks, limits)
    picks.update(cheap)
    parents = index["parent"][slots]
    dates = np.array([p["day"] for p in roster])[parents]
    np.savez_compressed(
        out / "comparison.npz",
        slots=slots,
        marks=marks,
        full=full,
        rms_db=ranks[:, 0],
        activity_score=ranks[:, 1],
        fraction=prob,
        **picks,
    )
    log("post_lock_scored", windows=count, parents=len(subset), ambiguous=bad, errors=0)
    result, daily = stats.report_taxa(slots, parents, dates, marks, full, picks, prob)
    result.update(
        audited=count,
        parents=len(subset),
        unusable_times=bad,
        comparison=sha256(out / "comparison.npz"),
        daily=write_rows(out / "daily.jsonl", daily),
        columns=list(stats.TAXA),
    )
    return result


def validation(proof, report, weights, external, y, inventory, dig):
    model = read(report / "detector.json")
    for path, h in [
        (weights / "detector.pt", model["checksum"]),
        (weights / "optimizer.pt", model["optimizer"]),
        (weights / "detector.json", inventory["report"]),
        (report / "dev_logits.npz", model["validation_logits"]),
        (report / "curve.json", model["curve"]),
    ]:
        require(sha256(path) == h, path.name)
    require(
        model["checksum"] == inventory["selector"]
        and all(inventory[k] == v for k, v in model["contract"].items()),
        "model identity",
    )
    hist = read(report / "curve.json")
    require(
        len(hist) == 25 and 1 + int(np.argmax([r["ap"] for r in hist])) == model["best_epoch"],
        "epoch choice",
    )
    with np.load(report / "dev_logits.npz", allow_pickle=False) as preds:
        dev = preds["slots"]
        require(np.array_equal(dev, np.flatnonzero(y >= 3)), "missing dev")
        check = stats.discrimination((y[dev] == 3).astype(int), preds["logit"])
    require(abs(check["ap"] - model["best_dev_ap"]) < 1e-5, "dev metric")
    ext = read(report / "external.json")
    require(
        proof["external"] == ext["source"]
        and sha256(report / "external.npz") == ext["output"]
        and sha256(external) == ext["source"]["source"],
        "reference inventory",
    )
    with np.load(report / "external.npz", allow_pickle=False) as predictions:
        z, overlap, key = [predictions[k] for k in ("logits", "overlap", "signatures")]
    require(
        len(z) == len(key) == len(overlap) == 1600
        and ext["collisions"] == int(overlap.sum())
        and not np.isin(key[~overlap], dig).any()
        and len(np.unique(key[~overlap])) == int((~overlap).sum()),
        "reference QC",
    )
    clips = [
        r["file"].split("/")[1:3]
        for r in rows(external)
        if r["file"].split("/")[1] in ("val", "test")
    ]
    split, taxa = np.array(clips).T
    require(
        len(split) == len(z) and len(set(taxa)) == 3 and {"neg", "srkw"} <= set(taxa),
        "reference roles",
    )
    labels = (taxa != "neg").astype(int)
    byrole = {}
    for role in ("val", "test"):
        sel = (split == role) & ~overlap
        byrole[role] = dict(
            stats.discrimination(labels[sel], z[sel]),
            excluded=int(((split == role) & overlap).sum()),
            counts={str(s): int((sel & (taxa == s)).sum()) for s in sorted(set(taxa))},
        )
    return dict(model=model, dev=check, reference=byrole)


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "roles",
        "selection",
        "report",
        "weights",
        "prior",
        "extension",
        "external",
        "dest",
    ):
        parser.add_argument(name, type=Path)
    for name in ("identity", "lock", "design"):
        parser.add_argument(name)
    opt = parser.parse_args()
    out = Path(os.environ["MMB_OUT"])
    base = Path(os.environ["MMB_Y"]) / "datasets"
    roots = dict(
        base=base / "marine-mammal-bench/ssl300-random-v2", prior=opt.prior, extra=opt.extension
    )
    log("verify_draw", lock=opt.lock, workers=2)
    proof, receipt, roster, index, g, dig, arms, limits, y = release.unlock(
        opt.roles, opt.selection, opt.report, opt.identity, opt.lock
    )
    require(receipt["inventory"]["design"] == opt.design, "protocol")
    validations = validation(
        proof, opt.report, opt.weights, opt.external, y, receipt["inventory"], dig
    )
    log("evidence_replayed", strata=len(limits), errors=0)
    records, addresses, additional = release.locate(
        roots["base"], opt.prior, opt.extension, proof, roster, index
    )
    manifest = release.export(
        opt.dest, roster, index, records, addresses, arms, dig, opt.lock, roots
    )
    metrics = audit_dori(
        base / "marine-mammal-bench/legacy16/catalogs/DORI-ONC.jsonl",
        proof,
        roster,
        additional,
        g,
        index,
        dig,
        arms,
        limits,
        roots,
        records,
        addresses,
        out,
    )
    save(
        out / "assessment.json",
        dict(
            selection=opt.lock,
            roles=opt.identity,
            protocol=opt.design,
            manifest=manifest,
            **validations,
            **metrics,
        ),
    )
    log(
        "post_lock_finished",
        verdict=metrics["decision"],
        sha256=sha256(out / "assessment.json"),
        errors=0,
    )


if __name__ == "__main__":
    main()
