"""Re-encoding and cut tolerant landmarks for cross-collection overlap audits.

This is a candidate generator, not a claim to recognize arbitrary transformations.
Exact source/PCM hashes, physical time checks and waveform verification are separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
import soundfile as sf

from .bandwidth import convert
from .io import key, log, read, reserve, rows, save, sha256, write_rows

RATE = 8000
HALF = 256
BITS = 192
WIDTH = 32
HANN = np.hanning(HALF*2).astype(np.float32)
ORDER = np.random.default_rng(2027).permutation(np.arange(10, 10+BITS))
PROJECTION = np.random.default_rng(41).standard_normal((BITS, BITS)).astype(np.float32)
DTYPE = np.dtype([("file", "<u4"), ("at", "<i8"), ("code", "<u4", (BITS//WIDTH,)),
                  ("amplitude", "<u4", (BITS//WIDTH,))])


def landmarks(x):
    """64-ms spectra at peaks of an audio difference signal, >=40 ms apart."""
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected finite, mono signal")
    if len(x) < 2*HALF:
        return np.empty(0, dtype=DTYPE)
    amplitude = np.abs(x[2:]-x[:-2])
    indices = 1 + np.flatnonzero((amplitude > 1e-9) &
                                (maximum_filter1d(amplitude, 641, mode="constant") == amplitude))
    indices = indices[(indices >= HALF) & (indices <= len(x)-HALF)]
    # Handle exact plateaus, including repeated quantized peaks.
    if len(indices):
        indices = indices[np.r_[True, np.diff(indices) > 320]]
    output = np.zeros(len(indices), dtype=DTYPE)
    for first in range(0, len(indices), 1024):
        subset = indices[first:first+1024]
        samples = x[subset[:, None]+np.arange(-HALF, HALF)]
        spectrum = abs(rfft(samples*HANN, axis=-1))
        diff = spectrum[:, ORDER] - spectrum[:, ORDER+3]
        code = diff > 0
        # Sign hash on real spectral differences. Less sensitive to quantization
        # of the weakest bins in quiet audio, complementary to the binary ranks.
        projected = (diff @ PROJECTION) > 0
        output["amplitude"][first:first+len(subset)] = np.ascontiguousarray(
            np.packbits(projected, axis=-1)).view("<u4")
        output["code"][first:first+len(subset)] = np.ascontiguousarray(np.packbits(code, axis=-1)).view("<u4")
    output["at"] = indices
    return output


def source_entries(root):
    verified = read(root/"cohorts.json")
    for group in ("species", "species_exclusions", "clicks", "hiceas", "field", "clips"):
        path = root/(group+".jsonl")
        if group in verified and verified[group]["sha256"] != sha256(path):
            raise ValueError("supervised source hash")
        for row in rows(path):
            yield entry(group, row["id"], row, row)
            if group == "clicks" and row["archive"] == "W":
                yield entry("W_archive", key("parent", row["id"]), row["parent"], row)


def entry(group, ident, r, meta):
    return dict(id=ident, collection=group, path=r["path"], pcm=r["pcm_f32"], file_sha=r["sha256"],
                channel=r["channel"], frames=r["frames"], rate=r["rate"], group=meta.get("group"),
                role=meta.get("role"), source=meta.get("archive", group))


def candidates(root, strata):
    for name in strata:
        folder = root/name
        verified = read(folder/"verified-counts.json")
        for role in ("train", "validation"):
            path = folder/(role+".jsonl")
            if verified["digests"][role] != sha256(path):
                raise ValueError("unverified acquisition")
            for r in rows(path):
                yield dict(id=r["parent_id"], collection="ssl", path=r["master_path"],
                    file_sha=r["master_sha256"], pcm=r["master_pcm_sha256"], rate=32000, channel=0,
                    frames=r["block_stop_sample_32k"]-r["block_start_sample_32k"], group=r["group_id"],
                    source=r["family"], source_sha=r["source_sha256"], source_pcm=r["source_pcm_sha256"],
                    role=role, stratum=r["stratum"], offset=r["block_start_sample_32k"],
                    starts=r["starts"], receipt=verified["digests"][role])


def signatures(pair):
    idx, r = pair
    parts = []
    path = Path(r["path"])
    if path.is_symlink() or not path.is_file():
        raise ValueError("unexpected path")
    # Log the hash of the selected physical channel. Hash every sample exactly once.
    digest = hashlib.sha256()
    fs = r["rate"]
    raw = r["collection"] != "ssl"
    with sf.SoundFile(path) as src:
        if len(src) != r["frames"] or fs != src.samplerate or r["channel"] >= src.channels:
            raise ValueError("changed file header")
        for a in range(0, len(src), fs*60):
            b = min(len(src), a+fs*60)
            lo, hi = max(0, a-fs), min(len(src), b+fs)
            src.seek(lo)
            x = src.read(hi-lo, dtype="float32" if raw else "int32", always_2d=True)
            x = np.ascontiguousarray(x[:, r["channel"]])
            digest.update(x[a-lo:b-lo])
            if not raw:
                x = x.astype(np.float32) / np.float32(2147483648)
            y = convert(x, fs, RATE)
            fp = landmarks(y)
            fp["at"] += lo*RATE//fs
            pos = fp["at"]
            keep = (pos*fs >= a*RATE) & (pos*fs < b*RATE)
            if not raw:
                starts = np.array(r["starts"], dtype=np.int64)
                centers = pos*4 + r["offset"]
                k = np.searchsorted(starts, centers, "right")-1
                keep &= (k >= 0) & (centers < starts[k]+80_000)
            parts.append(fp[keep])
    if digest.hexdigest() != r["pcm"]:
        raise ValueError("decoded channel hash changed")
    fp = np.concatenate(parts)
    fp["file"] = idx
    return fp


def build(items, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    reserve(out, 2**31)
    start = time.monotonic()
    total = 0
    meta = []
    with ThreadPoolExecutor(workers) as pool, (out/"landmarks.bin").open("wb") as file:
        for chunk in range(0, len(items), 512):
            work = items[chunk:chunk+512]
            for r, fp in zip(work, pool.map(signatures, enumerate(work, chunk))):
                v = {k: x for k, x in r.items() if k != "starts"}
                meta.append(dict(v, first=total, landmarks=len(fp)))
                file.write(fp)
                total += len(fp)
                if time.monotonic()-start >= 55:
                    log("fingerprints", files=len(meta), total=len(items), landmarks=total)
                    start = time.monotonic()
    if (out/"landmarks.bin").stat().st_size != total*DTYPE.itemsize or not total:
        raise ValueError("invalid landmark store")
    report = dict(rows=total, files=len(meta), rate=RATE, width=2*HALF, bits=BITS, projection=sha256(Path(__file__)), dtype=DTYPE.descr,
                  by_collection=Counter(r["collection"] for r in meta),
                  no_anchor=Counter(r["collection"] for r in meta if not r["landmarks"]),
                  index=write_rows(out/"index.jsonl", meta), features=sha256(out/"landmarks.bin"))
    save(out/"proof.json", report)
    log("built", **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--strata", nargs="+")
    args = parser.parse_args()
    items = candidates(args.root, args.strata) if args.strata else source_entries(args.root)
    build(list(items), args.out, args.workers)
