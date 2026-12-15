"""Paired cross-collection comparison of the boundary detector and energy controls."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from mmb.click_metrics import evaluate_file
from mmb.energy import AXIS, apply
from mmb.io import log, read, rows, save, sha256, write_rows
from mmb.uncertainty import draws, interval, ratio

TOLS = (20000000, 2500000)
ENERGY = ("8000", "16000", "32000")
SEEDS = (5, 11, 23)


def checked(root, receipt, field, filename):
    path = root / filename
    if sha256(path) != receipt[field]:
        raise ValueError("modified evidence: " + filename)
    return path


def raw(base, label, truth, splits, additional=None):
    if label in ENERGY:
        root = base / "v3_energy" / label
    else:
        seed = label.split("-")[1]
        root = (additional or base / ("v4_score" + seed)) / label
    receipt = read(root / "checked.json")
    scores = list(rows(checked(root, receipt, "scores", "scores.jsonl")))
    night = list(rows(checked(root, receipt, "night", "night.jsonl")))
    if label in ENERGY:
        lock = read(checked(root, receipt, "calibration", "locks.json"))
        per = []
        with np.load(checked(root, receipt, "features", "log_rms.npz"), allow_pickle=False) as z:
            for tag, q in lock.items():
                for uid in splits[tag]["transfer"]:
                    if uid in q["seen"]:
                        raise ValueError("energy leakage")
                    m, _ = evaluate_file(truth[uid], AXIS, q, apply(z[uid], q))
                    per.append(
                        dict(
                            id=uid,
                            tag=tag,
                            role="transfer",
                            count={
                                str(tol): m["main"][tol]["count"]
                                for tol in TOLS
                                if tol in m["main"]
                            },
                        )
                    )
    else:
        per = [
            r
            for r in rows(checked(root, receipt, "files", "files.jsonl"))
            if r["role"] == "transfer"
        ]
    m = "score23" if label == "nce-23" else "score11"
    root = (additional or base / f"v4_{m}") / "threshold" / label
    proof = read(root / "checked.json")
    exact = list(rows(checked(root, proof, "scores", "scores.jsonl")))
    if len(per) != 118 or len(night) != 22 or len(scores) != 160 or len(exact) != 22:
        raise ValueError("incomplete folds")
    return dict(per=per, night=night, scores=scores, exact=exact)


def combined(data, truth, splits, src, tol):
    target = "D8" if src == "W" else "W38" if tol == TOLS[0] else "W37"
    tags = [k for k in sorted(splits) if k[0] == src]
    held = {k for t in tags for k in splits[t]["transfer"] if target != "W37" or truth[k]["strict"]}

    def unit(i):
        return truth[i]["joint" if src == "D" else "group"]

    levels, w = draws([unit(i) for i in held])
    leave = 1 - np.eye(len(levels), dtype=np.int32)
    m = np.vstack((np.ones_like(w[:1]), leave, w))
    counts = []
    point = []
    for d in data:
        for tag in tags:
            r = int(tag[1:])
            per = {i["id"]: i for i in d["per"] if i["tag"] == tag and i["id"] in held}
            if set(per) != held:
                raise ValueError("different transfer files")
            terms = np.zeros((len(levels), 4), np.int64)
            for uid, f in per.items():
                terms[levels.index(unit(uid))] += f["count"][str(tol)]
            (row,) = [
                q
                for q in d["scores"]
                if q["source"] == src
                and q["role"] == "transfer"
                and q["rotation"] == r
                and q["cohort"] == target
                and q["tol"] == tol
                and q["nms"] == "main"
            ]
            (alarm,) = [
                q
                for q in d["night"]
                if q["source"] == src and q["rotation"] == r and q["nms"] == "main"
            ]
            (extra,) = [q for q in d["exact"] if q["tag"] == tag and q["tol"] == tol]
            if terms.sum(0).tolist() != [
                row["counts"][k] for k in ("tp", "fp", "fn", "duplicates")
            ]:
                raise ValueError("count disagreement")
            counts.append(terms)
            point.append(
                dict(
                    row["counts"],
                    ap=row["sensitivity_ap"],
                    far=alarm["far_per_hour"],
                    exact_f1=extra["f1"],
                    exact_far=extra["far_per_hour"],
                    seed=row["seed"],
                    tag=tag,
                    threshold=alarm["threshold"],
                    hours=alarm["hours"],
                )
            )
    # Average F1 across pretraining seeds and source rotations after pooling each run's test files.
    coeff = np.stack(counts, axis=1)
    hits = (m @ coeff.reshape(len(levels), -1)).reshape(len(m), len(point), 4)
    tp, fp, fn = hits[..., 0], hits[..., 1], hits[..., 2]
    boot = ratio(2 * tp, 2 * tp + fp + fn).mean(1)
    fields = (
        "f1",
        "precision",
        "recall",
        "tp",
        "fp",
        "fn",
        "duplicates",
        "ap",
        "far",
        "exact_f1",
        "exact_far",
        "hours",
    )
    metrics = {}
    for k in fields:
        values = [p[k] for p in point if p[k] is not None]
        if k != "precision" and len(values) != len(point):
            raise ValueError("missing " + k)
        metrics[k] = float(np.mean(values)) if values else None
        if k == "precision":
            metrics["defined_precision"] = len(values)
    if not np.isclose(metrics["f1"], boot[0]):
        raise ValueError("wrong aggregation")
    summaries = dict(
        files=len(held),
        groups=len(levels),
        cohort=target,
        n=len(point),
        far_min=min(p["far"] for p in point),
        far_max=max(p["far"] for p in point),
        f1_95=interval(boot[-len(w) :]),
        **metrics,
    )
    return summaries, boot, point


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--paired-controls", type=Path, help="Additional random-control scores for seeds 11 and 23"
    )
    opt = p.parse_args()
    base = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
    out = Path(os.environ["MMB_OUT"])
    root = base / "v3_roles"
    truth = {
        r["id"]: r for r in rows(checked(root, read(root / "roles.json"), "clicks", "clicks.jsonl"))
    }
    splits = read(base / "v4_boundary/design.json")["split"]
    cases = {name: [name] for name in ENERGY}
    cases.update(random=["random-5"], nce=["nce-" + str(k) for k in SEEDS])
    rawdata = {n: [raw(base, k, truth, splits) for k in ids] for n, ids in cases.items()}
    if opt.paired_controls:
        rawdata["random"] += [
            raw(base, "random-" + str(i), truth, splits, opt.paired_controls) for i in SEEDS[1:]
        ]
    results = []
    pairs = []
    runs = []
    for src in ("D", "W"):
        for tol in TOLS:
            stats = {}
            for name, data in rawdata.items():
                row, stats[name], detail = combined(data, truth, splits, src, tol)
                results.append(dict(name=name, source=src, tol=tol, **row))
                runs.extend(dict(name=name, source=src, tol=tol, **t) for t in detail)
            if opt.paired_controls:
                for seed, trained, random in zip(SEEDS, rawdata["nce"], rawdata["random"]):
                    for source, table in (("random", random), ("nce", trained)):
                        if any(r["seed"] != seed or r["model"] != source for r in table["scores"]):
                            raise ValueError("unexpected control pair")
                        stats[f"{source}-{seed}"] = combined([table], truth, splits, src, tol)[1]
                    delta = stats[f"nce-{seed}"] - stats[f"random-{seed}"]
                    pairs.append(
                        dict(
                            contrast=f"nce-random-{seed}",
                            source=src,
                            tol=tol,
                            f1=float(delta[0]),
                            leave_min=float(delta[1:-10000].min()),
                            leave_max=float(delta[1:-10000].max()),
                            **interval(delta[-10000:]),
                        )
                    )
            for label in ("32000", "16000", "8000", "random") if opt.paired_controls else ENERGY:
                delta = stats["nce"] - stats[label]
                pairs.append(
                    dict(
                        contrast="nce-" + label,
                        source=src,
                        tol=tol,
                        f1=float(delta[0]),
                        leave_min=float(delta[1:-10000].min()),
                        leave_max=float(delta[1:-10000].max()),
                        **interval(delta[-10000:]),
                    )
                )
    save(
        out / "boundary.json",
        dict(
            summary=results,
            comparisons=pairs,
            detail=write_rows(out / "boundary_runs.jsonl", runs),
            provider_completeness_assumed=True,
        ),
    )
    log("controls_done", comparisons=len(pairs), rows=len(results), errors=0)


if __name__ == "__main__":
    main()
