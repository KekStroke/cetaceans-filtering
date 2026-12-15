"""Score fixed operating points after sealing event times. No threshold tuning."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from mmb.events import TOLERANCES, match_detail
from mmb.io import log, read, rows, save, sha256, write_rows
from mmb.uncertainty import draws, finite, interval, ratio

from .boundary_report import SEEDS, TOLS, checked, combined, raw


def evaluate(truth, outputs, members, seeds, noise, tol, detail):
    levels, w = draws([v["joint"] if v["archive"] == "W" else v["group"] for v in members])
    weights = np.vstack([np.ones_like(w[:1]), 1 - np.eye(len(levels), dtype=np.int32), w])
    terms = np.zeros((len(levels), len(seeds), 4), np.int64)
    far, tails = [], []
    exposure = sum(truth[k]["duration_ns"] for k in noise) / 3.6e12
    for i, seed in enumerate(seeds):
        tails.append(0)
        far.append(sum(len(outputs[k]["signals"][seed]) for k in noise) / exposure)
        for r in members:
            k = r["id"]
            pred = outputs[k]
            group = r["joint" if r["archive"] == "W" else "group"]
            c = match_detail(pred["signals"][seed], r["toa_ns"], tol)
            terms[levels.index(group), i] += c
            tails[-1] += pred["partial"].get(seed, 0)
            detail.append(dict(id=k, group=group, method=seed, tol=tol, counts=c.tolist()))
    total = (weights @ terms.reshape(len(levels), -1)).reshape(len(weights), len(seeds), 4)
    tp, fp, fn, dups = total.transpose(2, 0, 1)
    boot = ratio(2 * tp, 2 * tp + fp + fn).mean(1)
    prec = ratio(tp[0], tp[0] + fp[0])
    valid = prec[np.isfinite(prec)]
    record = dict(
        f1=finite(boot[0]),
        f1_95=interval(boot[-len(w) :]),
        precision=float(valid.mean()) if len(valid) else None,
        defined_precision=len(valid),
        recall=finite(ratio(tp[0], tp[0] + fn[0]).mean()),
        ap=None,
        hours=exposure,
        by_seed=[
            dict(
                method=seed,
                tp=int(tp[0, i]),
                fp=int(fp[0, i]),
                fn=int(fn[0, i]),
                duplicates=int(dups[0, i]),
                far=float(far[i]),
            )
            for i, seed in enumerate(seeds)
        ],
        detections_in_tail=float(np.mean(tails)),
        short_files=sum(r["duration_ns"] < 10**10 for r in members),
        far=float(np.mean(far)),
        far_min=min(far),
        far_max=max(far),
        files=len(members),
        groups=len(levels),
        tol=tol,
    )
    return record, boot


def run(base, folder, out):
    lock = read(folder / "locked.json")
    if (
        lock["seeds"] != list(SEEDS)
        or lock["route"] != sha256(base / "v3_route/route.jsonl")
        or lock["master"] != sha256(base / "v3_controls/pack.json")
    ):
        raise ValueError("inputs have changed")
    outputs = {r["id"]: r for r in rows(checked(folder, lock, "predictions", "outputs.jsonl"))}
    root = base / "v3_roles"
    truth = {
        r["id"]: r for r in rows(checked(root, read(root / "roles.json"), "clicks", "clicks.jsonl"))
    }
    if len(outputs) != lock["files"] or set(outputs) != set(truth):
        raise ValueError("cohort mismatch")
    for k, p in outputs.items():
        if p["duration_ns"] != truth[k]["duration_ns"]:
            raise ValueError("duration")
        for pred in p["signals"].values():
            if pred != sorted(set(pred)) or (
                pred and (pred[0] < 0 or pred[-1] >= p["duration_ns"])
            ):
                raise ValueError("invalid event times")
    noise = {k for k, r in truth.items() if r.get("role") == "night"}
    splits = read(base / "v4_boundary/design.json")["split"]
    if len(noise) != 43 or not all(set(v["night"]) == noise for v in splits.values()):
        raise ValueError("different background")
    controls = dict(
        rms=[raw(base, "32000", truth, splits)],
        nce=[raw(base, "nce-" + str(k), truth, splits) for k in SEEDS],
    )
    results, pairs, detail = [], [], []
    for source in ("D", "W"):
        held = set(splits[source + "0"]["transfer"])
        if any(set(r["transfer"]) != held for t, r in splits.items() if t.startswith(source)):
            raise ValueError("different targets")
        for tol in TOLERANCES:
            members = [
                truth[k]
                for k in sorted(held)
                if tol == max(TOLERANCES) or truth[k].get("strict", True)
            ]
            cohort = ("W" if source == "D" else "D") + str(len(members))
            stats = {}
            for method, seeds in (("echo", list(map(str, SEEDS))), ("teager", ["teager"])):
                record, stats[method] = evaluate(truth, outputs, members, seeds, noise, tol, detail)
                results.append(dict(name=method, cohort=cohort, **record))
            if tol in TOLS:
                for method, c in controls.items():
                    stats[method] = combined(c, truth, splits, source, tol)[1]
                for ref in ("rms", "nce", "teager"):
                    delta = stats["echo"] - stats[ref]
                    pairs.append(
                        dict(
                            cohort=cohort,
                            contrast="echo-" + ref,
                            tol=tol,
                            f1=finite(delta[0]),
                            **interval(delta[-10000:]),
                        )
                    )
    save(
        out / "echo.json",
        dict(
            summary=results,
            comparisons=pairs,
            locked=sha256(folder / "locked.json"),
            independent_of_direction=True,
            cohort=sha256(root / "clicks.jsonl"),
            detail=write_rows(out / "by_file.jsonl", detail),
        ),
    )
    log("echo_scored", rows=len(results), pairs=len(pairs), errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    run(
        Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench",
        args.results,
        Path(os.environ["MMB_OUT"]),
    )
