"""Out-of-collection click recall and alarm rates at a fixed grid of thresholds.

There is only one provider-labelled night. Never choose or calibrate a
threshold on it. The operating point is fixed by the original source.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mmb.click_metrics import MAIN, SEEDS, suppress
from mmb.events import H, logit_threshold, peaks, tp_increments
from mmb.io import log, read, rows, save, sha256

CUTS = np.array([logit_threshold(i) for i in range(1, 100)])
COLUMNS = ("alarms", "tp", "fp", "fn", "recall", "f1", "hourly")


def prefix(z, ref, duration, radius):
    """Count surviving peaks and matched annotations at each cutoff."""
    if len(z) != (duration + H - 1) // H:
        raise ValueError("changed common grid")
    t = np.arange(len(z), dtype=np.int64) * H
    local = peaks(t, z, 0)
    active = local[z[local].astype(np.float64) >= CUTS[0]]
    ii = suppress(t, z, active, radius)
    s = z[ii].astype(np.float64)
    # Candidates below the smallest cutoff cannot suppress any retained peak.
    bins = np.searchsorted(CUTS, s, side="right")

    def cumulative(weight=None):
        return (
            np.bincount(bins, weights=weight, minlength=len(CUTS) + 1)[1:][::-1]
            .cumsum()[::-1]
            .astype(np.int64)
        )

    count = cumulative()
    if ref is None:
        return count, None
    return count, cumulative(tp_increments(t[ii], s, ref, MAIN))


def summarize(curve):
    """Aggregate equal-weight fitted models, never add up repeated nights."""
    out = {}
    for k, v in curve.items():
        a = np.asarray(v, dtype=float)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValueError("metric support")
        out[k] = dict(mean=a.mean(0).tolist(), low=a.min(0).tolist(), high=a.max(0).tolist())
    return out


def rowkey(r):
    return r["source"] + str(r["rotation"]), r["seed"]


def fixed_rows(path, digest, score):
    if sha256(path) != digest:
        raise ValueError("changed comparison")

    def keep(r):
        return (
            r["nms"] == "main"
            and r["layer"] == "selected"
            and r["head"] == "common"
            and (
                not score
                or (
                    r["role"] == "transfer"
                    and r["cohort"] == ("W38" if r["source"] == "D" else "D8")
                    and r["tol"] == MAIN
                )
            )
        )

    items = [r for r in rows(path) if keep(r)]
    sel = {rowkey(v): v for v in items}
    if len(items) != 33 or len(sel) != 33:
        raise ValueError("incomplete fixed thresholds")
    return sel


def run_model(args):
    model, paths, roles, digest = args
    fit, pred, out = [Path(paths[k]) for k in ("fit", "pred", "score")]
    receipt = read(out / "scored.json")
    inf = read(pred / "infer_complete.json")
    proof = read(fit / "fit_complete.json")
    if (
        sha256(fit / "fit_complete.json") != receipt["source"]
        or sha256(pred / "infer_complete.json") != receipt["inputs"]
        or receipt["roles"] != digest
        or inf["trained"] != proof["trained"]
        or receipt["model"] != inf["model"]
        or proof["model"] != model
        or inf["model"] != model
        or inf["axis"] != proof["axis"]
        or receipt["scope"] != "exploratory_full_file_negatives"
    ):
        raise ValueError("input identities")
    standard = fixed_rows(out / "scores.jsonl", receipt["scores"], True)
    background = fixed_rows(out / "night.jsonl", receipt["night"], False)
    last = time.monotonic()
    total = 0
    result = {}
    for side, files, labels in (("D", 38, 1738), ("W", 8, 5766)):
        metrics = {k: [] for k in COLUMNS}
        fixed = {k: [] for k in COLUMNS}
        codes = []
        items = [(k, v) for k, v in sorted(standard.items()) if k[0][0] == side]
        want = {(side + str(i), seed) for i in range(1 if side == "D" else 10) for seed in SEEDS}
        if {k for k, _ in items} != want:
            raise ValueError("incomplete transfer rotations")
        for (tag, seed), row in items:
            lock = fit / tag / str(seed) / "selected.json"
            if sha256(lock) != proof["trained"][tag]["selection_hashes"][str(seed)]:
                raise ValueError("changed source selection")
            config = read(lock)
            selected = [
                (k, v)
                for k, v in config["heads"].items()
                if v["depth"] == config["selected"] and not v["native"]
            ]
            if len(selected) != 1:
                raise ValueError("selected head")
            name, head = selected[0]
            radius = head["radius"]
            code = head["tuning"][str(radius)]["f1"]["threshold"]
            meta = inf["outputs"][tag]
            raw = (pred / "raw" / tag / str(seed) / (name + ".npz")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta["raw"][str(seed)][name]:
                raise ValueError("raw scores")
            total += len(raw)
            alarms, events, hits = np.zeros((3, len(CUTS)), np.int64)
            seconds = length = 0
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                for segment, m in (("transfer", files), ("night", 43)):
                    ids = meta["roles"][segment]
                    if len(ids) != m or len(set(ids)) != m:
                        raise ValueError("files")
                    for key in ids:
                        r = roles[key]
                        ns = r["duration_ns"]
                        night = segment == "night"
                        if night:
                            if r.get("role") != "night" or r["archive"] != "D":
                                raise ValueError("night")
                            seconds += ns
                            labels_here = None
                        else:
                            if r["archive"] != ("W" if side == "D" else "D") or (
                                side == "W" and r["role"] != "test"
                            ):
                                raise ValueError("different transfer set")
                            labels_here = r["toa_ns"]
                            length += len(labels_here)
                        count, tp = prefix(archive[key], labels_here, ns, radius)
                        if night:
                            alarms += count
                        else:
                            events += count
                            hits += tp
            hours = seconds / 3.6e12
            night = background[tag, seed]
            if (
                length != labels
                or abs(night["hours"] - hours) > 1e-10
                or night["threshold"] != code
                or abs(hours - 3.4468) > 0.0001
            ):
                raise ValueError("cohort or threshold")
            values = dict(
                alarms=alarms,
                tp=hits,
                fp=events - hits,
                fn=labels - hits,
                recall=hits / labels,
                f1=2 * hits / (labels + events),
                hourly=alarms / hours,
            )
            j = code - 1
            if not (0 <= j < len(CUTS)) or int(alarms[j]) != night["alarms"]:
                raise ValueError("night counts")
            if any(int(values[k][j]) != row["counts"][k] for k in ("tp", "fp", "fn")):
                raise ValueError("transfer counts")
            if any((np.diff(v) > 0).any() for v in (hits, events, alarms)):
                raise ValueError("nonmonotonic counts")
            codes.append(dict(seed=seed, tag=tag, threshold=code))
            for k, v in values.items():
                metrics[k].append(v)
                fixed[k].append([v[j]])
            if time.monotonic() - last > 55:
                log(
                    "curve_progress",
                    model=model,
                    side=side,
                    done=len(codes),
                    total=len(items),
                    errors=0,
                )
                last = time.monotonic()
        result[side] = dict(
            files=files,
            marks=labels,
            hours=hours,
            runs=len(items),
            locks=codes,
            curve=summarize(metrics),
            source=summarize(fixed),
        )
        log("curve_side", model=model, side=side, checks=len(codes), errors=0)
    return dict(results=result, read_bytes=total, source=sha256(out / "scored.json"))


def run(inputs, roles, out, workers):
    digest = sha256(roles / "clicks.jsonl")
    if digest != read(roles / "roles.json")["clicks"]:
        raise ValueError("cohort digest")
    index = {r["id"]: r for r in rows(roles / "clicks.jsonl")}
    if not inputs or workers < 1:
        raise ValueError("empty roster")
    log("alarm_curves", models=len(inputs), workers=workers, cutoffs=len(CUTS))
    models = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo = {pool.submit(run_model, (key, p, index, digest)): key for key, p in inputs.items()}
        for fut in as_completed(todo):
            key = todo[fut]
            models[key] = fut.result()
            save(out / (key + ".json"), models[key])
    save(
        out / "curves.json",
        dict(
            roles=digest,
            cutoffs=list(range(1, 100)),
            models=models,
            night_count=1,
            calibration_on_target=False,
            assumed_full_coverage=True,
        ),
    )
    log("alarm_curves_done", models=len(models), checks=len(models) * 33, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "roles", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    paths = {k: {n: a.root / val for n, val in v.items()} for k, v in read(a.inputs).items()}
    run(paths, a.roles, a.out, a.workers)
