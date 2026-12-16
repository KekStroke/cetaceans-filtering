"""Independent numerical implementation of the Project CETI buoy echo reference.

Follows the public server detector's stages. Uses scipy zero-phase filters,
SciPy peak ties, integer time indices and a per-recording PCG64 RNG. No
recording labels, calibration data, or fitted thresholds are read here.
This is not a bitwise reproduction of the MATLAB Signal Processing Toolbox.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, signal

from mmb.controlled import Reader
from mmb.io import key, log, read, rows, save, sha256, write_rows

from .echo_tables import coefficients

RATE = 48000
WINDOW = 10 * RATE
BAND = signal.butter(6, [2000, 22000], fs=RATE, btype="bandpass", output="sos")
SMOOTH = signal.butter(4, 20, fs=RATE, btype="lowpass", output="sos")
SEEDS = (5, 11, 23)


def energy(x):
    d = np.diff(x, prepend=x[0])
    return d[1:-1] ** 2 - d[:-2] * d[2:]


def candidates(y, include_scores=False):
    e = energy(y)
    highest = e.max()
    if highest <= 0:
        outputs = (e, np.empty(0, int))
        return outputs + (np.empty(0, int), np.empty(0, float)) if include_scores else outputs
    e /= highest
    scale = np.sqrt(np.mean(e * e) / 2)
    p = signal.find_peaks(e, height=scale, distance=RATE * 0.025)[0]
    radius = RATE // 20
    p = p[(p > radius) & (p + radius < len(e))]
    extra = np.empty(0, int), np.empty(0, float)
    if len(p):
        med = np.median(
            np.lib.stride_tricks.sliding_window_view(e, 2 * radius + 1)[p - radius - 1], axis=1
        )
        if include_scores:
            ok = np.flatnonzero(med > 0)
            idx = np.sort(ok[np.argsort(-e[p[ok]], kind="stable")[:60]])
            extra = p[idx], e[p[idx]] / med[idx]
        p = p[(med >= 0) & (e[p] > 100 * med)]
    outputs = e, np.sort(p[np.argsort(-e[p], kind="stable")[:60]])
    return outputs + extra if include_scores else outputs


def group_delays(x):
    """Average of 3-bin median-filtered group delays over [0,pi) on 512 bins."""
    n = np.arange(x.shape[1])
    ans = np.empty(len(x))
    for first in range(0, len(x), 128):
        part = x[first : first + 128]
        den = fft.rfft(part, n=1024, axis=1)[:, :512]
        num = fft.rfft(part * n, n=1024, axis=1)[:, :512]
        ratio = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1e-14)
        mid = ndimage.median_filter(ratio.real, size=(1, 3), mode="constant")
        ans[first : first + len(part)] = -mid.mean(1)
    return ans


def multipulse(e, center, rng, cache, fir=None, phase_cache=None):
    radius = round(RATE * 0.028)
    a = e[center - radius - 1 : center + radius].copy()
    a /= a.max()
    a[:15] = a[-16:] = 0
    for j in range(1, 92):
        distance = RATE * (0.001 + 0.0002 * (1 + j * 0.1) * (1 + rng.random()))
        loc = signal.find_peaks(a, height=0.001, distance=distance)[0]
        if len(loc) and np.count_nonzero(a[loc] == 1) == 1:
            break
        if rng.random() > 0.95:
            return None
    else:
        return None
    main = loc[a[loc].argmax()]
    loc = loc[abs(loc - main) <= round(0.018 * RATE)]
    top = loc[np.argsort(-a[loc], kind="stable")]
    second = None
    width = 0.0018
    if len(top) > 1:
        second = top[1]
        if (
            len(top) > 2
            and abs(second - main) <= abs(top[2] - main)
            and a[top[2]] > 0.7 * a[second]
        ):
            second = top[2]
        gap = abs(main - second) / RATE
        if 0.0018 < gap < 0.009:
            width = gap
    index = (center, int(main), None if second is None else int(second))
    if index in cache:
        return cache[index]
    win = round(RATE * (width - 0.0003))
    if second is not None:
        left_index, r = sorted([main, second])
        mask = np.zeros(len(a), bool)
        for v in (left_index, r):
            mask[v - 11 : v + 10] = True
        a = np.where(mask, a, 0) + ndimage.median_filter(np.where(mask, 0, a), 25, mode="constant")
        start, stop = int(np.ceil(left_index - 0.2 * win)) - 1, round(r + 1.2 * win)
    else:
        start, stop = round(main - 0.5 * win) - 1, round(main + 2 * win)
    z = a[max(0, start) : min(len(a), stop)]
    ipi = None
    if len(z) - win - 2 > 100:
        frames = np.lib.stride_tricks.sliding_window_view(energy(z), win + 1)
        if phase_cache is None:
            df = group_delays(frames)
        else:
            if index not in phase_cache:
                phase_cache[index] = group_delays(frames)
            df = phase_cache[index]
        if fir is None:
            phase = signal.sosfiltfilt(SMOOTH, df)
        else:
            if len(df) < 2 * (len(fir) - 1):
                raise ValueError("FIR too long for phase")
            phase = np.convolve(df, fir, mode="same")
        phase += abs(phase.mean())
        if phase.max() > 0:
            peaks = signal.find_peaks(phase / phase.max(), height=0.5, distance=RATE * 0.001)[0]
            if len(peaks) > 1:
                strongest = peaks[np.argsort(phase[peaks])[-2:]]
                ipi = gap if second is not None else abs(strongest[1] - strongest[0]) / RATE
    cache[index] = ipi
    return ipi


def slope(x):
    n = np.arange(len(x), dtype=float)
    n -= n.mean()
    return -np.dot(n, x) / np.dot(n, n)


def features(ipi):
    order = np.argsort(-ipi, kind="stable")
    t = ipi[order] * 1000
    slopes = np.array([slope(t[i : i + 4]) for i in range(len(t) - 3)])
    intervals = []
    run = 0
    for i, s in enumerate(slopes):
        if abs(s) >= 0.15:
            if i - run >= 2:
                intervals.append(np.arange(run, i + 3))
            run = i + 1
    if intervals:
        best = min(intervals, key=lambda idx: (-len(idx), np.std(t[idx])))
        order, t = order[best], t[best]
    return order, slope(t), np.std(t, ddof=1)


def rejected(p, x, y):
    """Fixed ninth operating point of the published phase-space exclusion test."""
    a, b = p["lim_d"][[0, 8]]
    d, c = p["lim_u"][[0, 8]]
    low, high = p["L_shape"][[0, 8]] * x
    return (
        (a < x < b and low < y < np.polyval(p["T0"], x))
        or (b < x < c and low < y < high)
        or (c < x < d and low < y < np.polyval(p["T3"], x))
        or (p["l5"][0] < x < p["l6"][0] and np.polyval(p["T4"], x) < y < p["T6"][0] * x)
        or (x > p["l6"][0] and p["T5"][0] * x < y < p["T6"][0] * x)
    )


@lru_cache(maxsize=61)
def triples(n):
    return np.array(list(combinations(range(n), 3)), int)


def sequence(loc, amplitude):
    """Consistent triples, followed by disjoint greedy continuation chains."""
    if len(loc) < 3:
        return np.empty(0, int)
    tri = triples(len(loc))
    left, right = np.diff(loc[tri], axis=1).T / RATE
    v = amplitude[tri]
    diversity = v.sum(1) ** 2 / np.maximum(1e-30, 3 * (v * v).sum(1))
    keep = (abs(np.log(right / left)) < 0.22) & (diversity > 0.7) & (right > 0.42) & (right < 1.8)
    t = tri[keep]
    if len(t) < 2:
        return np.empty(0, int)
    if len(t) == 2:
        return np.unique(t)
    freq, similarity = right[keep], diversity[keep]
    links = []
    for i, (a, b, c) in enumerate(t):
        connect = (t[:, 1] == c) & ((t[:, 0] == a) | (t[:, 0] == b)) & (abs(freq - freq[i]) < 0.2)
        valid = [j for j in np.flatnonzero(connect) if j > i]
        links.append(sorted(valid, key=lambda j: -similarity[j]))
    best = []
    triples_as_sets = [set(row) for row in t]
    for start in range(max(1, len(t) - 4)):
        available = set(range(start, len(t)))
        selected = []
        while available:
            i = min(available)
            chain = [t[i, 0]]
            start_i = i
            while True:
                j = next((j for j in links[i] if j in available), None)
                if j is None:
                    break
                chain.append(t[j, 0])
                i = j
            if i == start_i:
                available.remove(i)
                continue
            seq = set(chain + list(t[i, 1:]))
            if len(seq) >= 4:
                selected.extend(sorted(seq))
            available = {j for j in available if seq.isdisjoint(triples_as_sets[j])}
        if len(selected) > len(best):
            best = selected
    return np.array(sorted(best), int)


def adaptive(t, values):
    steps = np.linspace(values.min(), values.max(), 100)
    support = []
    for cut in steps:
        distance = np.diff(t[values > cut]) / RATE
        support.append(np.histogram(distance[distance > 0.4], bins=np.linspace(0, 2, 20))[0].max())
    return steps[np.argmax(support)] if max(support) >= 4 else np.inf


def echo(y, e, loc, params, rng, cache, *, audit=None, fir=None, phase_cache=None):
    if audit is None:
        audit = Counter()
    audit["windows"] += 1
    audit["candidates"] += len(loc)
    if len(loc) < 3:
        return np.empty(0, int)
    audit["three_candidates"] += 1
    ipi = [multipulse(e, v, rng, cache, fir, phase_cache) for v in loc]
    take = np.array([x is not None for x in ipi])
    audit["multipulses"] += int(take.sum())
    if take.sum() < 3:
        return np.empty(0, int)
    audit["three_ipi"] += 1
    subset, x, s = features(np.array([v for v in ipi if v is not None]))
    if rejected(params, x, s):
        return np.empty(0, int)
    audit["ipi_region"] += 1
    times = loc[take]
    amp = np.array([y[i - 721 : i + 720].max() for i in times])
    subset = np.sort(subset)
    if len(sequence(times[subset], amp[subset])) <= 0.1 * len(subset):
        return np.empty(0, int)
    audit["sequence"] += 1
    threshold = adaptive(times, e[times])
    if threshold < 1:
        valid = e[times] >= threshold
        times, amp = times[valid], amp[valid]
    audit["adaptive"] += int(len(times) >= 3)
    final = times[sequence(times, amp)]
    audit["detected"] += int(len(final) > 0)
    audit["outputs"] += len(final)
    return final


def evaluate_file(job):
    record, base, pars = job
    ident = record["id"]
    waves = archive(base)
    x, hz = waves.master(ident)
    if hz != 32000 or hz not in waves.items[ident]["digital_rates"]:
        raise ValueError("expected 32 kHz reference signal")
    y = signal.resample_poly(x.astype(float), 3, 2)
    del x
    if not np.isfinite(y).all() or abs(len(y) - record["duration_ns"] * RATE / 1e9) > 4:
        raise ValueError("master clock")
    predictions = {k: [] for k in ("teager", *map(str, SEEDS))}
    rng = {k: np.random.default_rng(int(key(ident, k)[:16], 16)) for k in SEEDS}
    tail = {}
    for a in range(0, len(y), WINDOW):
        sample = y[a : a + WINDOW]
        z = signal.sosfiltfilt(BAND, np.pad(sample, (0, WINDOW - len(sample))))
        e, loc = candidates(z)
        loc = loc[loc < len(sample)]
        cache = {}
        active = {"teager": loc}
        for k in SEEDS:
            active[str(k)] = echo(z, e, loc, pars, rng[k], cache)
        for name, t in active.items():
            ns = np.rint((a + t) * (1e9 / RATE)).astype(np.int64)
            ns = ns[ns < record["duration_ns"]]
            predictions[name].extend(ns.tolist())
            if len(sample) < WINDOW:
                tail[name] = len(ns)
    return dict(
        id=ident,
        duration_ns=record["duration_ns"],
        signals=predictions,
        windows=(len(y) + WINDOW - 1) // WINDOW,
        partial=tail,
    )


@lru_cache(maxsize=1)
def archive(base):
    return Reader(base, verify=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("master", type=Path)
    p.add_argument("route", type=Path)
    p.add_argument("parameters", type=Path)
    opt = p.parse_args()
    pars = coefficients(opt.parameters)
    index = opt.route / "route.jsonl"
    if sha256(index) != read(opt.route / "route.json")["route"]:
        raise ValueError("route receipt")
    files = [r for r in rows(index) if r["task"] == "clicks"]
    if len(files) != 120 or len(set(r["id"] for r in files)) != len(files):
        raise ValueError("wrong click cohort")
    out = Path(os.environ["MMB_OUT"])
    start = last = time.monotonic()
    workers = min(2, int(os.environ["MMB_CPU"]))
    log("echo_start", files=len(files), workers=workers, seeds=SEEDS, hz=RATE, window_s=10)
    Reader(opt.master)
    output = []
    with ProcessPoolExecutor(workers) as pool:
        for v in pool.map(evaluate_file, ((r, opt.master, pars) for r in files)):
            output.append(v)
            if len(output) in (1, 5) or time.monotonic() - last > 55:
                last = time.monotonic()
                log(
                    "echo_progress",
                    files=len(output),
                    seconds=last - start,
                    errors=0,
                    windows=sum(t["windows"] for t in output),
                )
    save(
        out / "locked.json",
        dict(
            source=sha256(Path(__file__)),
            route=sha256(index),
            seeds=SEEDS,
            master=sha256(opt.master / "pack.json"),
            parameters=sha256(opt.parameters / "verified.json"),
            table=sha256(Path(__file__).with_name("echo_tables.json")),
            files=len(output),
            predictions=write_rows(out / "outputs.jsonl", output),
        ),
    )
    log("echo_complete", files=len(output), seconds=time.monotonic() - start, errors=0)


if __name__ == "__main__":
    main()
