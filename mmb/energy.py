"""Deterministic bandwidth-matched energy control. No target-side fitting."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .click_metrics import evaluate_file, night_table, role_tables, suppress
from .clickdata import routes, source_split
from .controlled import Reader
from .events import H, calibrate, peaks, radius
from .features import Inputs
from .io import log, read, reserve, rows, save, sha256, write_rows

AXIS = (0, H, 2000)
TAGS = ("D0", *(f"W{i}" for i in range(10)))


def log_rms(x, duration_ns, hz):
    """Fourth-order bandpass, even reflection and the [-16, +15] sample support."""
    edge = min(14000., .45*hz)
    sos = butter(4, [2000., edge], btype="bandpass", fs=32000, output="sos")
    y = sosfiltfilt(sos, x, padtype="even")
    nodes = (duration_ns+H-1)//H
    if abs(len(x)-duration_ns*32000/1e9) > 2 or (nodes-1)*40 > len(x):
        raise ValueError("inconsistent parent duration")
    padded = np.pad(y, (16, 16), mode="reflect")
    view = np.lib.stride_tricks.sliding_window_view(padded, 32)[::40][:nodes]
    rms = np.sqrt(np.einsum("ij,ij->i", view, view)/32)
    if len(rms) != nodes or not np.isfinite(rms).all():
        raise ValueError("energy grid mismatch")
    return np.log(np.maximum(rms, 1e-12)).astype(np.float32)


def fit(features, split, labels):
    center = np.concatenate([features[k] for k in split["train"]])
    lo, mid, hi = np.percentile(center, (25, 50, 75))
    r = radius(labels[k] for k in split["dev"])
    opt = dict(native=False, median=float(mid), scale=max(float(hi-lo), 1e-6),
               radius=r, tuning={}, training_nodes=len(center))

    def candidates(distance):
        for k in split["calibration"]:
            z = apply(features[k], opt)
            t = np.arange(len(z),dtype=np.int64)*H
            retained = suppress(t,z,peaks(t,z,0),distance)
            yield t[retained], z[retained], labels[k]

    for distance in sorted({r,0}):
        opt["tuning"][str(distance)] = calibrate(candidates(distance))
    return opt


def apply(x, opt):
    return ((x.astype(np.float64)-opt["median"])/opt["scale"]).astype(np.float32)


def evaluate(truth, fixed, xs, records, hz, out):
    pooled, tab, alarms = [], [], []
    tick = time.monotonic()
    for tag in TAGS:
        split = source_split(records, tag[0], int(tag[1:]))
        opt = fixed[tag]
        info = dict(model="energy", hz=hz, source=tag[0], rotation=int(tag[1:]), seed=None)
        for role in ("test", "transfer", "night"):
            items = []
            for k in split[role]:
                if k in opt["seen"]:
                    raise ValueError("leakage into detector evaluation")
                raw = apply(xs[k],opt)
                v, _ = evaluate_file(truth[k], AXIS, opt, raw)
                items.append((truth[k],v))
            if role == "night":
                alarms.extend(night_table(items, info))
            elif role == "test" and tag[0] == "W":
                pooled.extend(items)
            else:
                tab.extend(role_tables(items, dict(info,role=role)))
            if time.monotonic()-tick > 55:
                tick = time.monotonic()
                log("energy_scoring", tag=tag, hz=hz, role=role)
    tab.extend(role_tables(pooled, dict(model="energy", hz=hz, source="W", role="test", rotation=None,seed=None)))
    result = dict(scores=write_rows(out/"scores.jsonl",tab), night=write_rows(out/"night.jsonl",alarms),
                  rows=len(tab), alarms=len(alarms), scope="exploratory_full_file_negatives",
                  calibration=sha256(out/"locks.json"), features=sha256(out/"log_rms.npz"))
    if len(tab) != 160 or len(alarms) != 22:
        raise ValueError("incomplete control analysis")
    save(out/"checked.json", result)
    log("energy_complete", hz=hz, **result)


def process(a):
    master, audio = Reader(a.inputs), Inputs(a.audio)
    records, labels = routes(a.route, audio)
    if any(set(master.items[r["id"]]["digital_rates"]) != {8000,16000,32000} for r in records):
        raise ValueError("cohort changed")
    if sha256(a.roles/"clicks.jsonl") != read(a.roles/"roles.json")["clicks"]:
        raise ValueError("click labels changed")
    for hz in a.bands:
        dest = a.out/str(hz)
        dest.mkdir(parents=True, exist_ok=False)
        reserve(dest, 2**29)
        last = time.monotonic()

        def energy(r):
            return r["id"], log_rms(master.signal(r["id"], hz), r["duration_ns"], hz)
        xs = {}
        with ThreadPoolExecutor(a.workers) as pool:
            for k, z in pool.map(energy, records):
                xs[k] = z
                if time.monotonic()-last > 55:
                    log("energy_extract", hz=hz, files=len(xs))
                    last = time.monotonic()
        np.savez(dest/"log_rms.npz", **xs)
        fixed = {}
        for tag in TAGS:
            split = source_split(records, tag[0], int(tag[1:]))
            fixed[tag] = dict(fit(xs, split, labels), seen=sorted(split["train"]+split["dev"]+split["calibration"]))
        save(dest/"locks.json", fixed)
        truth = {r["id"]:r for r in rows(a.roles/"clicks.jsonl")}
        if (set(truth) != set(xs) or any(truth[r["id"]]["duration_ns"] != r["duration_ns"] for r in records)
                or any(t["full_coverage_verified"] for t in truth.values())):
            raise ValueError("incorrect signal or coverage contract")
        evaluate(truth, read(dest/"locks.json"), xs, records, hz, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("inputs","audio","route","roles","out"):
        p.add_argument(name, type=Path)
    p.add_argument("--bands", type=int, nargs="+", default=[8000,16000,32000])
    p.add_argument("--workers", type=int, default=2)
    process(p.parse_args())
