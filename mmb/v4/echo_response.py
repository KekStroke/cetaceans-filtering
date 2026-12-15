"""Audit the echo front end, retain a distinct phase-only and joint FIR control."""

from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

from mmb.controlled import Reader
from mmb.io import key, log, read, rows, save, sha256, write_rows

from .echo import BAND, RATE, SEEDS, WINDOW, archive, candidates, echo, group_delays
from .echo_tables import coefficients


def fir_filter(lowpass):
    """Use published band edges, 0.1 dB ripple and 60 dB stopband attenuation."""
    nyq = RATE / 2
    f = 0.99 - 0.98 * 0.85
    edges = (
        [0, 20, 20 + f * (nyq - 20), nyq]
        if lowpass
        else [0, 2000 * (1 - f), 2000, 22000, 22000 + f * (nyq - 22000), nyq]
    )
    target = [1, 0] if lowpass else [0, 1, 0]
    ripple = (10 ** (0.1 / 20) - 1) / (10 ** (0.1 / 20) + 1)
    budgets = [ripple if value else 0.001 for value in target]

    def candidate(half):
        try:
            b = signal.remez(
                2 * half + 1,
                edges,
                target,
                weight=1 / np.array(budgets),
                fs=RATE,
                maxiter=100,
                grid_density=64,
            )
        except ValueError:
            return None
        x, g = signal.freqz(b, worN=2**16, include_nyquist=True, fs=RATE)
        resp = np.abs(g)
        errors = np.array(
            [
                np.max(np.abs(resp[(x >= lo) & (x <= hi)] - v))
                for lo, hi, v in zip(edges[::2], edges[1::2], target)
            ]
        )
        if np.isfinite(b).all() and np.all(errors <= budgets):
            return b, dict(
                order=2 * half, delay=half, edges=edges, budget=budgets, errors=errors.tolist()
            )

    imin, imax = (1, 32) if lowpass else (1, 400)
    while imax - imin > 1:
        k = (imin + imax) // 2
        if candidate(k) is None:
            imin = k
        else:
            imax = k
    for k in range(max(2, imax - 5), imax + 2):
        result = candidate(k)
        if result is not None:
            return result
    raise ValueError("no verified FIR within order limit")


def test_filters():
    x = np.random.default_rng(2).normal(size=(4, 125))
    reference = [-signal.medfilt(signal.group_delay((a, [1.0]), w=512)[1], 3).mean() for a in x]
    np.testing.assert_allclose(group_delays(x), reference, atol=1.0e-7, rtol=1.0e-7)
    low, phase_response = fir_filter(True)
    band, b = fir_filter(False)
    if len(low) > 51:
        raise ValueError("phase filter too long")
    return low, band, dict(phase=phase_response, bandpass=b, group_delay_n=512)


def measure(inp):
    old, master, pars, low, band = inp
    ident = old["id"]
    x, hz = archive(master).master(ident)
    if hz != 32000:
        raise ValueError("unexpected master")
    y = signal.resample_poly(x.astype(float), 3, 2)
    rng = {
        label: {k: np.random.default_rng(int(key(ident, k)[:16], 16)) for k in SEEDS}
        for label in ("initial", "phase", "joint")
    }
    results, counts, times, strength = {}, {}, [], []
    for label in rng:
        results[label] = dict(
            id=ident,
            duration_ns=old["duration_ns"],
            windows=old["windows"],
            partial={},
            signals={k: [] for k in old["signals"]},
        )
        counts[label] = Counter()
    for offset in range(0, len(y), WINDOW):
        clip = y[offset : offset + WINDOW]
        padded = np.pad(clip, (0, WINDOW - len(clip)))
        initial = signal.sosfiltfilt(BAND, padded)
        joint = signal.oaconvolve(padded, band, mode="same")
        e, pts, loc, values = candidates(initial, True)
        e2, pts2 = candidates(joint)
        keep = (loc < len(clip)) & (np.rint((offset + loc) * 1.0e9 / RATE) < old["duration_ns"])
        times.extend(np.rint((offset + loc[keep]) * (1.0e9 / RATE)).astype(np.int64).tolist())
        strength.extend(values[keep].tolist())
        shared = {}
        for label in rng:
            w, q, p = (joint, e2, pts2) if label == "joint" else (initial, e, pts)
            p = p[p < len(clip)]
            cache = {}
            phase_cache = shared if label != "joint" else None
            active = {"teager": p}
            for seed in SEEDS:
                active[str(seed)] = echo(
                    w,
                    q,
                    p,
                    pars,
                    rng[label][seed],
                    cache,
                    audit=counts[label],
                    fir=None if label == "initial" else low,
                    phase_cache=phase_cache,
                )
            for k, arr in active.items():
                ns = np.rint((offset + arr) * (1e9 / RATE)).astype(np.int64)
                ns = ns[ns < old["duration_ns"]]
                results[label]["signals"][k].extend(ns.tolist())
                if len(clip) < WINDOW:
                    results[label]["partial"][k] = len(ns)
    if old != results["initial"]:
        raise ValueError("reference replay mismatch")
    return (
        dict(id=ident, time=times, value=strength, counts=counts),
        results["phase"],
        results["joint"],
    )


def main():
    base = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
    out = Path(os.environ["MMB_OUT"])
    workers = min(2, int(os.environ["MMB_CPU"]))
    parameters = base / "v4_echo_tables/parameters"
    master = base / "v3_controls"
    src = base / "v4_echo"
    proof = read(src / "locked.json")
    if (
        proof["master"] != sha256(master / "pack.json")
        or proof["predictions"] != sha256(src / "outputs.jsonl")
        or proof["parameters"] != sha256(parameters / "verified.json")
    ):
        raise ValueError("changed replay input")
    log("filter_start", workers=workers, files=proof["files"])
    low, band, check = test_filters()
    np.savez(out / "filters.npz", phase=low, band=band)
    check["coefficients"] = sha256(out / "filters.npz")
    save(out / "response.json", check)
    log("filters_verified", phase=check["phase"], band=check["bandpass"])
    Reader(master)
    pars = coefficients(parameters)
    records, phase, joint = [], [], []
    start = tick = time.monotonic()
    with ProcessPoolExecutor(workers) as executor:
        for meta, p, j in executor.map(
            measure, ((r, master, pars, low, band) for r in rows(src / "outputs.jsonl"))
        ):
            records.append(meta)
            phase.append(p)
            joint.append(j)
            if len(records) == 1 or time.monotonic() - tick >= 55:
                tick = time.monotonic()
                log("filter_progress", files=len(records), seconds=tick - start, errors=0)
    if len(records) != proof["files"]:
        raise ValueError("incomplete replay")
    hashes = dict(
        original=sha256(src / "locked.json"),
        coefficients=sha256(out / "response.json"),
        code=sha256(Path(__file__)),
        detector=sha256(Path(__file__).with_name("echo.py")),
        scores=write_rows(out / "teager.jsonl", records),
    )
    for name, items in [("phase", phase), ("joint", joint)]:
        p = out / name
        result = dict(
            proof,
            source=hashes["detector"],
            variant=name,
            code=hashes["code"],
            filters=hashes["coefficients"],
            predictions=write_rows(p / "outputs.jsonl", items),
        )
        save(p / "locked.json", result)
        hashes[name] = sha256(p / "locked.json")
    save(out / "verified.json", hashes)
    log("filters_done", files=len(records), seconds=time.monotonic() - start, errors=0)


if __name__ == "__main__":
    main()
