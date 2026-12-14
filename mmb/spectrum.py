"""Inspect digital bandwidth and signal integrity without inferring natural passbands.

Physical sample rates, calibration records and measured spectral support are
reported separately. A weak band in one recording is not a calibration curve.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from scipy.fft import rfft, next_fast_len
import soundfile as sf

from .fingerprint import source_entries, candidates
from .io import log, save, write_rows

BINS = 36
WIDTH = 500


@lru_cache(maxsize=128)
def axis(rate):
    width = next_fast_len(max(256, int(rate*.04)))
    fft_bin = np.floor(np.fft.rfftfreq(width, 1/rate)/WIDTH).astype(int)
    starts = np.searchsorted(fft_bin, np.arange(BINS+1))
    return np.hanning(width).astype(np.float32), starts


def diagnostic(batch, rate):
    """Forty-ms, non-overlapping Hann frames. Integrate power in half-kHz bands."""
    hann, edges = axis(rate)
    if batch.ndim != 1 or not np.isfinite(batch).all():
        raise ValueError("expected finite mono data")
    if len(batch) < len(hann):
        batch = np.pad(batch, (0, len(hann)-len(batch)))
    n = len(batch)//len(hann)
    frames = batch[:n*len(hann)].reshape(n, len(hann))
    z = rfft(frames*hann)
    power = np.square(z.real) + np.square(z.imag)
    # A cumulative sum in float32 would lose faint lines near a strong fundamental.
    prefix = np.cumsum(power, axis=-1, dtype=np.float64)
    sums = np.diff(np.c_[np.zeros(n), prefix][:, edges], axis=1)
    scale = .5*len(hann)*np.dot(hann, hann)
    return sums/scale, np.mean(frames.astype(np.float64)**2, axis=-1)


def measure(r):
    fs = r["rate"]
    parts, power = [], []
    clipped = silent = n = 0
    hop = len(axis(fs)[0])
    with sf.SoundFile(r["path"]) as stream:
        if fs != stream.samplerate or len(stream) != r["frames"] or r["channel"] >= stream.channels:
            raise ValueError("inconsistent PCM header")
        for x in stream.blocks(blocksize=hop*512, dtype="float32", always_2d=True):
            data = x[:, r["channel"]]
            n += len(data)
            clipped += int((abs(data) >= 1-2**-15).sum())
            v, rms2 = diagnostic(data, fs)
            silent += int((rms2 == 0).sum())
            parts.append(v)
            power.append(rms2)
    if n != r["frames"] or not n:
        raise ValueError("short read")
    bands = np.concatenate(parts, axis=0)
    ps = np.concatenate(power)
    count = min(BINS, fs//(WIDTH*2))
    active = ps >= np.percentile(ps, 90)
    # Equal width bins, apart from DC. Values are relative to full-scale amplitude 1.
    def db(v):
        return np.round(10*np.log10(np.maximum(v[:count], 1e-19)), 3).tolist()
    typical = db(np.median(bands, axis=0))
    bright = db(np.median(bands[active], axis=0))
    upper = db(np.percentile(bands, 99, axis=0))
    return dict(id=r["id"], family=r["source"], collection=r["collection"], rate=fs,
                channel=r["channel"], seconds=n/fs, frames=len(ps), energized=int(active.sum()),
                med_db=typical, upper_db=upper, active_db=bright,
                silence=silent, clipped_input=clipped, sha=r["file_sha"],
                stratum=r.get("stratum"), role=r.get("role"))


def run(data, out, workers):
    data = list(data)
    result = []
    last = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(data), 256):
            for r in pool.map(measure, data[i:i+256]):
                result.append(r)
                if time.monotonic()-last >= 55:
                    log("spectrum", done=len(result), total=len(data))
                    last = time.monotonic()
    summary = {}
    for stratum in sorted({r["stratum"] or r["family"] for r in result}):
        records = [r for r in result if (r["stratum"] or r["family"]) == stratum]
        summaries = {}
        for high in (4, 8, 16):
            subset = [r for r in records if r["rate"] >= high*2000]
            if not subset:
                continue
            # The upper band ends 500 Hz below Nyquist of this condition.
            j = 2*high-2
            levels = np.array([r["upper_db"] for r in subset], dtype=object)
            v = np.array([b[j]-np.median(b[2:6]) for b in levels])
            u = np.array([b[j] for b in levels])
            summaries[high] = dict(n=len(subset), dbfs_p01_p50_p99=np.percentile(u, [1,50,99]).tolist(),
                                   relative_p01_p50_p99=np.percentile(v, [1,50,99]).tolist())
        summary[stratum] = dict(count=len(records), bands=summaries,
                                 silent=sum(r["frames"] == r["silence"] for r in records),
                                 clips=sum(r["clipped_input"] > 0 for r in records))
    proof = dict(by_stratum=summary, files=len(data), by_collection=Counter(r["collection"] for r in result),
                 bin_hz=WIDTH, spectrum=write_rows(out/"spectra.jsonl", result))
    save(out/"spectra.json", proof)
    log("spectrum_checked", files=len(data), strata=len(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--strata", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    inputs = candidates(args.root, args.strata) if args.strata else source_entries(args.root)
    run(inputs, args.out, args.workers)
