"""Paired, fixed-checkpoint secondary transfer contrasts on matched tasks.

All components use precommitted selection decisions. No comparison of a
student with a reference contributes to the original ranking. Outputs that
include a restricted site must stay with that site.
"""

from __future__ import annotations

import argparse
import os
from itertools import product
from pathlib import Path

import numpy as np

from mmb import aggregate as agg
from mmb.band_contrasts import click_roles
from mmb.io import log, read, rows, save, sha256
from mmb.owner import owner

from .paired_ssl import planned_pairs
from .ranking import describe, field_extra, species

STRICT = 2_500_000
COVERAGE = "exploratory_full_file_negatives"


def digest_check(root, scores, model, click_sha, common, checkpoint=None):
    lock = read(scores / "scored.json")
    fit = read(agg.verified(root / "fit_complete.json", lock["source"]))
    code = fit.get("student", fit.get("files", {}).get("checkpoint"))
    identity = (fit.get("sources", fit.get("source")), fit["route"])
    if (
        lock["scope"] != COVERAGE
        or fit["scope"] != COVERAGE
        or lock["roles"] != click_sha
        or lock["model"] != model
        or fit["model"] != model
        or fit.get("technical")
        or set(fit["trained"]) != set(agg.TAGS)
        or common.setdefault("identity", identity) != identity
        or (checkpoint is not None and checkpoint != code)
    ):
        raise ValueError("cohort, source or model identity changed")
    if model == "P8_D8":
        if fit["rate"] != 16000 or fit["pre"] != 16000 or not code:
            raise ValueError("paired animal2vec controls must use the same passband")
    elif code and lock.get("coverage") != "selected_both_grids":
        raise ValueError("wrong student score coverage")
    stream = list(rows(agg.verified(scores / "scores.jsonl", lock["scores"])))
    night = list(rows(agg.verified(scores / "night.jsonl", lock["night"])))
    if any(r["primary_f1"] is not None or r["primary_ap"] is not None for r in stream):
        raise ValueError("point annotations only")
    return fit, lock, stream, night, code


def keep(rows_, side, head):
    filt = [
        r
        for r in rows_
        if r["source"] == side
        and r["head"] == head
        and r["nms"] == "main"
        and r["layer"] == "selected"
    ]
    data = {(r["rotation"], r["seed"]): r for r in filt}
    grid = product(range(1 if side == "D" else 10), agg.SEEDS)
    if len(data) != len(filt) or set(data) != set(grid):
        raise ValueError("missing or duplicate measurement")
    return data


def grouped(ref, fit, lock, roots, side, head, stream, night, samples):
    """Rebuild each individual thresholded score before averaging over fits."""
    source, root = roots
    cohort = "D8" if side == "W" else "W38"
    eligible = [r for r in stream if r["role"] == "transfer"]
    strict = "D8" if side == "W" else "W37"
    frames = [(cohort, agg.MAIN), (strict, agg.MAIN), (strict, STRICT)]
    tables = [
        keep((r for r in eligible if r["cohort"] == name and r["tol"] == tol), side, head)
        for name, tol in frames
    ]
    alarms = keep(night, side, head)
    index = samples.index[side]
    counts = np.zeros((len(index), len(alarms), len(frames), 3), np.int64)
    detail = []
    for col, (rotation, seed) in enumerate(sorted(alarms)):
        tag = side + str(rotation)
        pick = read(
            agg.verified(
                source / tag / str(seed) / "selected.json",
                fit["trained"][tag]["selection_hashes"][str(seed)],
            )
        )
        name = head + str(pick["selected"])
        key = f"{tag}/{seed}/{name}"
        folder = root / "contributions" / key
        entry = read(agg.verified(folder / "counts.json", lock["heads"][key]))
        if (
            entry["lock"] != pick["heads"][name]
            or entry["lock"]["native"] != (head == "native")
            or entry["tag"] != tag
            or entry["seed"] != seed
            or entry["model"] != lock["model"]
        ):
            raise ValueError("calibration or layer changed")
        files = agg.verified(folder / "files.jsonl", entry["contributions"])
        target = agg.keyed((r for r in rows(files) if r["role"] == "transfer"), ref)
        for uid, r in target.items():
            obs = ref[uid]
            if (
                r["group"] != obs["group"]
                or r["duration_ns"] != obs["duration_ns"]
                or r["strict"] != obs.get("strict", True)
            ):
                raise ValueError("recording alignment")
            for k, (name_, tol) in enumerate(frames):
                if name_ == "W37" and not r["strict"]:
                    continue
                count = r["results"]["main"][str(tol)]["count"]
                if not count or count[0] + count[2] != len(obs["toa_ns"]):
                    raise ValueError("ground truth support or missing threshold")
                counts[index[r["group"]], col, k] += count[:3]
        values = [t[rotation, seed] for t in tables]
        alarm = alarms[rotation, seed]
        if (
            alarm["files"] != 43
            or alarm["hours"] <= 0
            or not np.isclose(alarm["alarms"] / alarm["hours"], alarm["far_per_hour"])
        ):
            raise ValueError("alarm exposure")
        main = values[0]
        detail.append(
            dict(
                seed=seed,
                rotation=rotation,
                depth=pick["selected"],
                support=main["annotations"],
                ap=main["sensitivity_ap"],
                precision=main["counts"]["precision"],
                recall=main["counts"]["recall"],
                duplicates=main["counts"]["duplicates"],
                f1=[r["counts"]["f1"] for r in values],
                far=alarm["far_per_hour"],
                hours=alarm["hours"],
            )
        )
    f1 = agg.f1(samples.total(side, counts))
    np.testing.assert_allclose(f1[0], [r["f1"] for r in detail], atol=1e-12, rtol=0)
    base, matched, exact = f1.mean(1).T
    values = dict(main=base, matched=matched, strict=exact, tolerance=matched - exact)
    extra = {}
    for metric in ("ap", "far", "hours", "duplicates", "precision", "recall"):
        arr = [r[metric] for r in detail if r[metric] is not None]
        extra[metric] = dict(
            mean=float(np.mean(arr)) if arr else None,
            defined=len(arr),
            low=float(min(arr)) if arr else None,
            high=float(max(arr)) if arr else None,
        )
    return values, dict(fits=detail, **extra)


def effects(values, samples):
    """Differences and equal-weight seed means on paired resampling draws."""
    cond = {k: dict(v) for k, v in values.items()}
    for tag in ("A", "B", "RMS"):
        a, b = tag + "17", tag + "29"
        if a in cond and b in cond:
            if set(cond[a]) != set(cond[b]):
                raise ValueError("unpaired training seeds")
            cond[tag + "_mean"] = {k: (v + cond[b][k]) / 2 for k, v in cond[a].items()}
    result = {}
    pairs = [
        *planned_pairs(),
        ("small", "original"),
        ("full", "original"),
        ("A29", "A17"),
        ("B29", "B17"),
        ("RMS29", "RMS17"),
    ]
    for left, right in pairs:
        if left in cond and right in cond:
            result[left + "-" + right] = {
                k: describe(cond[left][k] - cond[right][k], samples[k])
                for k in sorted(set(cond[left]) & set(cond[right]))
            }
    return result, {
        n: {k: describe(v, samples[k]) for k, v in row.items()} for n, row in cond.items()
    }


PRIMARY = {"A", "B", "original", "A17", "B17", "RMS17", "small", "full"}
FILTER_ARMS = {"uniform300", "ranked300"}
REPLICATES = {"A29", "B29", "RMS29"}


def require_roster(cases, complete, primary_complete):
    filtered = FILTER_ARMS & set(cases)
    if filtered and filtered != FILTER_ARMS:
        raise ValueError("missing filter arm")
    if complete and primary_complete:
        raise ValueError("choose a single coverage contract")
    if complete or primary_complete:
        expected = PRIMARY | filtered | (REPLICATES if complete else set())
        if set(cases) != expected:
            raise ValueError("incomplete condition roster")
    return sorted(REPLICATES) if primary_complete else []


def common_proof(case, model, row, checkpoint):
    base = Path(row["common"])
    proof = read(base / "verified.json")
    receipt = base / "species" / model / "receipt.json"
    expected = "a_uniform" if case == "A" else "b_active"
    wh = base / "whistle" / expected / "receipt.json"
    sp = read(receipt)
    if (
        proof["arm"] != case
        or proof["checkpoint"] != checkpoint
        or sp["checkpoint"] != checkpoint
        or read(wh)["checkpoint"] != checkpoint
        or proof["species"] != sha256(receipt)
        or proof["whistle"] != sha256(wh)
    ):
        raise ValueError("different checkpoint across tasks")
    for split in ("linked", "pcm_f32"):
        score = read(Path(row["species"]) / model / split / "scores.json")
        if score["hashes"]["features"] != sp["features_sha"]:
            raise ValueError("different species embeddings")
    if (
        read(Path(row["whistle"]) / "whistle_summary.json")[expected]["evidence"]
        != proof["whistle"]
    ):
        raise ValueError("different whistle embeddings")
    return proof


def student_proof(case, model, row, checkpoint, fit_sha, cohort):
    """Bind the secondary heads to the immutable probe weights and inventories."""
    root = Path(row["common"])
    signed = root / "verified.json"
    arms = read(signed)
    keys = ("clicks", "species", "field", "whistle")
    for task in keys:
        ref = arms[task + "/" + model]
        if ref["model"]["checkpoint"] != checkpoint or ref["name"] != case or not checkpoint:
            raise ValueError("mixed student checkpoints")
    if arms["clicks/" + model]["fit"] != fit_sha:
        raise ValueError("different click head")
    probe = Path(row["probe"]) / "U20000" / "verified.json"
    state = read(probe)
    if (
        state["student"] != checkpoint
        or state["name"] != case
        or state["step"] != 20000
        or state["dev"]
        or state["roles"] != cohort
    ):
        raise ValueError("different development or final probe")
    evidence = {"inventory": sha256(signed), "paired_probe": sha256(probe)}
    for task in ("species", "whistle"):
        receipt = root / task / model / "receipt.json"
        ref = arms[task + "/" + model]
        item = read(receipt)
        if (
            ref["receipt"] != sha256(receipt)
            or item["files"] != ref["model"]
            or item["model"] != model
        ):
            raise ValueError("student feature inventory mismatch")
        evidence[task] = ref["receipt"]
        if task == "species":
            for mode in ("linked", "pcm_f32"):
                head = read(Path(row["species"]) / model / mode / "scores.json")
                if head["hashes"]["features"] != item["features_sha"]:
                    raise ValueError("different student embeddings")
        elif (
            read(Path(row["whistle"]) / "whistle_summary.json")[model]["evidence"] != ref["receipt"]
        ):
            raise ValueError("different student whistle receipt")
    directory = Path(row["field"])
    check = read(directory.parent / "checked.json")
    if (
        check["source"] != sha256(signed)
        or check["cohort"] != cohort
        or check["receipts"]["A"] != sha256(directory / "internal_A.json")
        or model not in check["models"]
        or not check["internal_only"]
    ):
        raise ValueError("different student field scores")
    return dict(evidence, field=check["receipts"]["A"])


def run(cfg, out):
    owner()
    roles = Path(cfg["roles"])
    _, hashes, ref, groups = agg.role_data(roles)
    targets, digest = click_roles(roles)
    samplers = {
        side: agg.Samples({side: {r["group"] for r in observations.values()}})
        for side, observations in targets.items()
    }
    tapes = agg.Samples({"W": {r["joint"] for r in ref["S"].values()}})
    dates = agg.Samples({"A": groups["A"]})
    primary = cfg.get("primary_complete", False)
    deferred = require_roster(cfg["cases"], cfg.get("complete", False), primary)
    values, samples, details, common = {}, {}, {}, {}
    for case, row in cfg["cases"].items():
        name = row["model"]
        if case in ("A", "B") and name != "P8_D8":
            raise ValueError("wrong pretraining unit")
        if case == "original" and name != "beats":
            raise ValueError("missing teacher")
        scores = values[case] = {}
        info = details[case] = dict(name=name)

        def add(key, measurement, rep):
            if samples.setdefault(key, rep) is not rep:
                raise ValueError("unpaired groups")
            scores[key] = measurement

        if "species" in row:
            loc = row["species"]
            sp, _ = species(dict(linked=loc, pcm_f32=loc), name, ref["S"], tapes, hashes)
            for k, u in sp.items():
                add("species_" + k, u, tapes)
        if "field" in row:
            site = row["field"]
            field = agg.field(Path(site), name, ref["A"], dates)
            for k in ("O", "K", "K10"):
                add(k, field[k], dates)
            info.update(site=field_extra(site, name)["A"], time_ap=field["AP"])
        if "clicks" in row:
            c = row["clicks"]
            roots = Path(c["fit"]), Path(c["score"])
            fit, lock, stream, night, checkpoint = digest_check(
                *roots, name, digest, common, row.get("checkpoint")
            )
            info.update(fit=lock["source"], prediction=lock["inputs"], checkpoint=checkpoint)
            if case not in ("original", "A", "B") and ("common" in row or primary):
                info["common"] = student_proof(
                    case, name, row, checkpoint, lock["source"], sha256(roles / "roles.json")
                )
            if name == "P8_D8" and "field" in row:
                if "common" in row or primary:
                    info["common"] = common_proof(case, name, row, checkpoint)
                manifest = read(Path(row["transfer"]) / "transfer.json")[name]
                if manifest["student"] != checkpoint or manifest["rate"] != 16000:
                    raise ValueError("different checkpoints within condition")
            for side in ("D", "W"):
                for head in ("common",) if name == "P8_D8" else ("common", "native"):
                    key = side + "_" + head
                    vector, info[key] = grouped(
                        targets[side], fit, lock, roots, side, head, stream, night, samplers[side]
                    )
                    for k, item in vector.items():
                        add(key + "_" + k, item, samplers[side])
        log("transfer_rebuilt", case=case, metrics=len(scores), errors=0)
    if cfg.get("complete") or primary:
        for arm, measures in values.items():
            ref_case = "A" if arm in ("A", "B") else "original"
            if set(measures) != set(values[ref_case]) or not {
                "D_common_main",
                "W_common_main",
                "O",
                "K",
            } <= set(measures):
                raise ValueError("incomplete secondary outcomes")
        if "species_linked" not in values["original"] or (
            primary and "species_linked" not in values["A"]
        ):
            raise ValueError("full-species comparison missing")
        ids = [v.get("checkpoint") for k, v in details.items() if k != "original"]
        if not all(ids) or len(ids) != len(set(ids)):
            raise ValueError("unexpected shared checkpoint")
    diffs, results = effects(values, samples)
    save(
        out / "secondary.json",
        dict(
            contrasts=diffs,
            estimates=results,
            details=details,
            internal_only=True,
            roles=sha256(roles / "roles.json"),
            complete=cfg.get("complete", False),
            primary_complete=primary,
            deferred=deferred,
            click_coverage="unmarked intervals treated as negative; provider completeness assumed",
        ),
    )
    save(
        out / "verified.json",
        dict(
            cases=list(values),
            internal_only=True,
            comparisons=len(diffs),
            digest=sha256(out / "secondary.json"),
        ),
    )
    log("secondary_complete", comparisons=len(diffs), errors=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    run(read(parser.parse_args().config), Path(os.environ["MMB_OUT"]))
