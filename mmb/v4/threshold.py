"""Secondary calibration diagnostic, continuous versus the fixed v3 1..99 grid.

The primary tables are immutable. This is an after-the-fact sensitivity check.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mmb.click_metrics import summarize, suppress
from mmb.clickdata import routes, source_split
from mmb.energy import TAGS, apply
from mmb.events import H, match_detail, peaks, pr_curve
from mmb.features import Inputs
from mmb.io import log, read, rows, save, sha256, write_rows

REP = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
DEST = Path(os.environ["MMB_OUT"])


def choose(examples):
    values, tp, k, n = pr_curve(examples)
    assert n > 0 and len(tp)
    f1 = 2 * tp / (k + n)
    j = int(np.argmax(f1))
    return dict(cut=float(values[j]), tp=int(tp[j]), count=int(k[j]), n=int(n), f1=float(f1[j]))


def candidates(z, dist, limit=None):
    t = np.arange(len(z), dtype=np.int64) * H
    keep = peaks(t, z, 0)
    if limit is not None:
        keep = keep[z[keep] >= limit]
    p = suppress(t, z, keep, dist)
    return t[p], z[p]


def run(name):
    folder = DEST / "threshold" / name
    audio = Inputs(REP / "v3_audio")
    records, labels = routes(REP / "v3_route", audio)
    if name.isdigit():
        origin = REP / "v3_energy" / name
        assert sha256(origin / "log_rms.npz") == read(origin / "checked.json")["features"]
        files = {tag: origin / "log_rms.npz" for tag in TAGS}
    else:
        kind, seed = name.split("-")
        origin = (REP / "v4_score5" if seed == "5" else DEST) / name
        assert sha256(origin / "locks.json") == read(origin / "checked.json")["locks"]
        raw = Path(os.environ.get("MMB_BOUNDARY", REP / "v4_boundary"))
        files = {tag: raw / (tag + "-" + seed) / kind / "distance.npz" for tag in TAGS}
    locks = read(origin / "locks.json")
    cuts = {}
    for tag in TAGS:
        split = source_split(records, tag[0], int(tag[1:]))
        opt = locks[tag]
        if not name.isdigit():
            assert sha256(files[tag]) == opt["input"]
        with np.load(files[tag], allow_pickle=False) as z:

            def examples():
                for k in split["calibration"]:
                    assert k in opt["seen"]
                    t, s = candidates(apply(z[k], opt), opt["radius"])
                    yield t, s, labels[k]

            fit = choose(examples())
        codes = opt["tuning"][str(opt["radius"])]["f1"]
        if codes and fit["f1"] + 1.0e-10 < codes["f1"]:
            raise ValueError("inconsistent calibration")
        cuts[tag] = dict(
            fit, grid=codes, calibration=split["calibration"], source=sha256(origin / "locks.json")
        )
    save(folder / "exact.json", cuts)
    key = Path(os.environ.get("MMB_ROLES", REP / "v3_roles"))
    assert sha256(key / "clicks.jsonl") == read(key / "roles.json")["clicks"]
    truth = {r["id"]: r for r in rows(key / "clicks.jsonl")}
    summary = []
    details = []
    tick = time.monotonic()
    for tag in TAGS:
        opt = locks[tag]
        split = source_split(records, tag[0], int(tag[1:]))
        cut = cuts[tag]["cut"]
        with np.load(files[tag], allow_pickle=False) as z:
            merged = {}
            hours = 0.0
            alarms = 0
            for k in split["transfer"] + split["night"]:
                if k in opt["seen"]:
                    raise ValueError("leakage")
                night = k in split["night"]
                t, _ = candidates(apply(z[k], opt), opt["radius"], cut)
                if night:
                    alarms += len(t)
                    hours += truth[k]["duration_ns"] / 3.6e12
                else:
                    for tol in (20000000, 2500000):
                        if tol != 20000000 and not truth[k].get("strict", True):
                            continue
                        count = match_detail(t, truth[k]["toa_ns"], tol)
                        merged.setdefault(tol, []).append(count)
                        details.append(dict(tag=tag, tol=tol, id=k, count=count.tolist()))
                if time.monotonic() - tick > 55:
                    tick = time.monotonic()
                    log("exact_threshold", model=name, tag=tag, errors=0)
            assert len(split["night"]) == 43
            for tol, parts in merged.items():
                summary.append(
                    dict(
                        name=name,
                        tag=tag,
                        source=tag[0],
                        tol=tol,
                        hours=hours,
                        alarms=alarms,
                        far_per_hour=alarms / hours,
                        files=len(parts),
                        cut=cut,
                        **summarize(np.sum(parts, 0)),
                    )
                )
    assert len(summary) == 22
    save(
        folder / "checked.json",
        dict(
            scores=write_rows(folder / "scores.jsonl", summary),
            files=write_rows(folder / "files.jsonl", details),
            locked=sha256(folder / "exact.json"),
        ),
    )
    log("calibration_checked", model=name, errors=0)
    return name


if __name__ == "__main__":
    with ProcessPoolExecutor(min(int(os.environ["MMB_CPU"]), len(sys.argv) - 1)) as pool:
        results = list(pool.map(run, sys.argv[1:]))
    save(DEST / "threshold/checked.json", results)
