"""Exploratory source-only SNR calibration of fixed Teager candidates.

The upper panel describes fixed thresholds on the one background recording
night; none of those points is chosen by inspecting target performance.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np

from mmb.clickdata import routes, source_split
from mmb.events import TOLERANCES, event_ap, match_detail, pr_curve
from mmb.features import Inputs
from mmb.io import log, read, rows, save, sha256
from mmb.uncertainty import draws, finite, interval, ratio

from .boundary_report import SEEDS, TOLS, checked, combined, raw
from .echo_score import evaluate

CUTS = (10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200, 102400)
TAGS = ("D0", *(f"W{j}" for j in range(10)))


def fit(examples):
    scores, tp, n, total = pr_curve(examples)
    if not len(scores) or not total or not tp[-1]:
        raise ValueError("no identifiable threshold at 20 ms")
    f1 = 2 * tp / (n + total)
    j = int(np.argmax(f1))
    return dict(
        threshold=float(scores[j]),
        best=float(f1[j]),
        n=int(n[j]),
        tp=int(tp[j]),
        positives=total,
        trials=len(scores),
    )


def validate(records, plan):
    splits = {}
    for tag in TAGS:
        split = source_split(records, tag[0], int(tag[1:]))
        if split != plan["split"][tag]:
            raise ValueError("source replay differs")
        sets = [set(s) for s in split.values()]
        if sum(map(len, sets)) != len(set.union(*sets)):
            raise ValueError("role overlap")
        splits[tag] = split
    return splits


def compatible(records, tol=0):
    """Fraction of marked clicks with a second mark a compatible ICI later, within a block.

    Diagnostic of annotation spacing, not an upper bound on detector F1.
    """
    hit = 0
    total = 0
    for r in records:
        t = np.sort(np.asarray(r["toa_ns"], np.int64))
        total += len(t)
        edge = (1 + t // 10**10) * 10**10
        i = np.searchsorted(t, t + 420_000_000 - tol, "right")
        j = np.searchsorted(t, np.minimum(edge, t + 1_800_000_000 + tol))
        hit += int((j > i).sum())
    return dict(total=total, compatible=hit, fraction=hit / total)


def metrics(members, noise, scores, cuts, tol):
    groups = [r["joint"] if r["archive"] == "W" else r["group"] for r in members]
    levels, boot = draws(groups)
    weights = np.vstack([np.ones_like(boot[:1]), 1 - np.eye(len(levels), dtype=np.int32), boot])
    hours = sum(r["duration_ns"] for r in noise) / 3.6e12
    alarms = np.concatenate([scores[r["id"]][1] for r in noise])
    runs = {}
    signals = [(*scores[r["id"]], r["toa_ns"]) for r in members]
    ap = event_ap(signals, tol)
    blocks = {}
    for cut in sorted(set([*cuts.values(), *CUTS])):
        terms = np.zeros((len(levels), 4), np.int64)
        for group, (t, s, ref) in zip(groups, signals):
            terms[levels.index(group)] += match_detail(t[s >= cut], ref, tol)
        tp, fp, fn, d = (weights @ terms).T
        blocks[cut] = ratio(2 * tp, 2 * tp + fp + fn)
        runs[cut] = dict(
            cut=cut,
            ap=ap,
            tp=int(tp[0]),
            fp=int(fp[0]),
            fn=int(fn[0]),
            duplicates=int(d[0]),
            precision=finite(ratio(tp[0], tp[0] + fp[0])),
            recall=finite(ratio(tp[0], tp[0] + fn[0])),
            f1=finite(blocks[cut][0]),
            far=float((alarms >= cut).sum() / hours),
            hours=hours,
        )
    data = [dict(runs[cut], tag=tag) for tag, cut in cuts.items()]
    summary = {}
    for k in ("tp", "fp", "fn", "duplicates", "precision", "recall", "f1", "far", "hours", "ap"):
        values = [r[k] for r in data if r[k] is not None]
        summary[k] = float(np.mean(values)) if values else None
        if k == "precision":
            summary["defined_precision"] = len(values)
    estimate = np.mean([blocks[cut] for cut in cuts.values()], axis=0)
    if not np.isclose(estimate[0], summary["f1"]):
        raise ValueError("comparison mismatch")
    summary.update(
        f1_95=interval(estimate[-10000:]),
        far_min=min(r["far"] for r in data),
        far_max=max(r["far"] for r in data),
        runs=data,
        fixed=[runs[x] for x in CUTS],
    )
    return summary, estimate


def run(base, src, out):
    hashes = read(src / "verified.json")
    first = base / "v4_echo"
    old = read(checked(first, hashes, "original", "locked.json"))
    packed = list(rows(checked(src, hashes, "scores", "teager.jsonl")))
    scores = {
        r["id"]: (np.asarray(r["time"], dtype=np.int64), np.asarray(r["value"])) for r in packed
    }
    data = Inputs(base / "v3_audio")
    records, labels = routes(base / "v3_route", data)
    if len(packed) != len(records) or set(scores) != {r["id"] for r in records}:
        raise ValueError("different inputs")
    for times, signals in scores.values():
        if (
            (np.diff(times) <= 0).any()
            or not np.isfinite(signals).all()
            or times.shape != signals.shape
        ):
            raise ValueError("invalid scores")
    design = read(base / "v4_boundary/design.json")
    splits = validate(records, design)
    cutoffs = {
        t: fit([(*scores[k], labels[k]) for k in v["calibration"]]) for t, v in splits.items()
    }
    save(
        out / "source.json",
        dict(
            cuts=cutoffs,
            calibration={t: s["calibration"] for t, s in splits.items()},
            scores=hashes["scores"],
            roles=sha256(base / "v3_route/route.jsonl"),
        ),
    )
    log("thresholds_sealed", n=len(cutoffs))
    # The separate role ledger, including target annotations, is only opened here.
    roles = base / "v3_roles"
    truth = {
        r["id"]: r
        for r in rows(checked(roles, read(roles / "roles.json"), "clicks", "clicks.jsonl"))
    }
    for k, y in labels.items():
        if y != truth[k]["toa_ns"]:
            raise ValueError("source annotations drifted")
    noise = [r for r in truth.values() if r.get("role") == "night"]
    ids = {r["id"] for r in noise}
    if any(set(s["night"]) != ids for s in splits.values()):
        raise ValueError("night cohort")
    fixed = {r["id"]: r for r in rows(checked(first, old, "predictions", "outputs.jsonl"))}
    phase = {}
    for pipeline in ("initial", "phase", "joint"):
        phase[pipeline] = {}
        for group in ("D", "W", "noise", "all"):
            stage = Counter()
            for r in packed:
                k = r["id"]
                category = "noise" if k in ids else truth[k]["archive"]
                if group in ("all", category):
                    stage.update(r["counts"][pipeline])
            phase[pipeline][group] = dict(stage)
    controls = dict(
        rms=[raw(base, "32000", truth, splits)],
        nce=[raw(base, "nce-" + str(seed), truth, splits) for seed in SEEDS],
    )
    result = []
    pairs = []
    for source in ("W", "D"):
        held = splits[source + "0"]["transfer"]
        cuts = {t: r["threshold"] for t, r in cutoffs.items() if t.startswith(source)}
        for tol in TOLERANCES:
            use = [truth[k] for k in held if tol == max(TOLERANCES) or truth[k].get("strict", True)]
            cohort = use[0]["archive"] + str(len(use))
            row, stats = metrics(use, noise, scores, cuts, tol)
            result.append(
                dict(source=source, cohort=cohort, tol=tol, spacing=compatible(use), **row)
            )
            if tol in TOLS:
                other = {
                    name: combined(c, truth, splits, source, tol)[1] for name, c in controls.items()
                }
                _, other["fixed"] = evaluate(truth, fixed, use, ["teager"], ids, tol, [])
                for label, arr in other.items():
                    v = stats - arr
                    pairs.append(
                        dict(
                            contrast="calibrated-" + label,
                            f1=finite(v[0]),
                            cohort=cohort,
                            source=source,
                            tol=tol,
                            **interval(v[-10000:]),
                        )
                    )
    save(
        out / "calibrated.json",
        dict(
            source=sha256(out / "source.json"),
            diagnostics=phase,
            comparisons=pairs,
            summary=result,
            exploratory=True,
        ),
    )
    log("teager_complete", comparisons=len(pairs), rows=len(result), errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scores", type=Path)
    args = p.parse_args()
    run(
        Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench",
        args.scores,
        Path(os.environ["MMB_OUT"]),
    )
