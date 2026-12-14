"""100 real technical windows, FIR tests and parity with whole-parent conversion.

This is a bounded reader/optimizer probe. It never authorizes full pretraining.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.signal import firwin, freqz
import soundfile as sf

from .bandwidth import band_view
from .io import key, log, read, reserve, rows, save, sha256, write_rows
from .window_reader import read_ssl_window

RATE, SIZE = 32000, 80000
BANDS = (8000, 16000, 32000)


def tones():
    t = np.arange(SIZE)/RATE
    results = {}
    center = slice(24000, 56000)
    for band in BANDS:
        values = {}
        for hz in (1000, 6000, 12000):
            x = np.sin(2*np.pi*hz*t).astype(np.float32)
            y = band_view(x, RATE, band, RATE)
            level = 20*np.log10(max(1e-12, np.linalg.norm(y[center])/np.linalg.norm(x[center])))
            values[str(hz)] = float(level)
            if (hz < band/2 and abs(level) > 1) or (hz > band/2 and level > -40):
                raise ValueError(f"tone {band}/{hz}: {level}")
        taps, transition = 1, None
        if band < RATE:
            ratio = RATE//band
            taps = 20*ratio+1
            w, response = freqz(firwin(taps, 1/ratio, window=("kaiser", 8.6)), worN=131072, fs=RATE)
            level = 40*np.log10(np.maximum(abs(response), 1e-10))
            transition = [float(w[np.flatnonzero(level <= db)[0]]) for db in (-1, -40)]
        p = np.zeros(SIZE, dtype=np.float32)
        p[SIZE//2] = 1
        original = band_view(p, RATE, band, RATE)
        shifted = band_view(np.roll(p, 40), RATE, band, RATE)
        if abs(original.argmax()-SIZE//2) > 1 or shifted.argmax()-original.argmax() != 40:
            raise ValueError("impulse timing")
        results[str(band)] = dict(db=values, roundtrip_minus1_minus40_hz=transition,
                                  taps=taps, peak=int(original.argmax()), shift=40)
    return results


def select(folder):
    verified = read(folder/"verified-counts.json")
    for role, want in (("train", 80), ("validation", 20)):
        filename = folder/(role+".jsonl")
        if sha256(filename) != verified["digests"][role]:
            raise ValueError("stratum not verified")
        cohort = []
        for row in rows(filename):
            if (row["block_start_sample_32k"] or row["parent_n_samples_32k"] != row["block_stop_sample_32k"]
                    or row["source_header_hz"] != 256000 or "1689" not in row["recorder"]
                    or row["high_to_low_db_median"] < -45 or row["clipped"] or row["channel"] != 0):
                continue
            for start in row["starts"]:
                uid = key("ssl300-random-v2", row["parent_id"], row["channel"], start)
                edge = start == 0 or start + SIZE == row["parent_n_samples_32k"]
                cohort.append((not edge, key("MMB21", "reader", uid), uid, row, start))
        if len(cohort) < want:
            raise ValueError("insufficient technical windows")
        for _, _, uid, row, start in sorted(cohort)[:want]:
            yield row, dict(window_id=uid, parent_id=row["parent_id"], group_id=row["group_id"],
                            split=role, family=row["family"], stratum=row["stratum"], master_hz=RATE,
                            n_samples_32k=SIZE, eligible_max_hz=RATE, start_sample_32k=start,
                            source_sha256=row["source_sha256"], channel=row["channel"],
                            parent_n_samples_32k=row["parent_n_samples_32k"], block_start_sample_32k=0,
                            scope="reader_check_only")


def prepare(folder, out):
    reserve(out, 2**30)
    bundle = out/"smoke"
    target = bundle/"audio"
    target.mkdir(parents=True, exist_ok=True)
    log("technical", source=folder.name)
    checks = tones()
    parents, by_parent = {}, defaultdict(list)
    for r, v in select(folder):
        pid = r["parent_id"]
        parents[pid] = r
        by_parent[pid].append(v)
    records = []
    start = time.monotonic()
    errors = {str(b): 0. for b in BANDS}
    left = right = interior = 0
    hashes = {}
    for pid, group in sorted(by_parent.items()):
        p = parents[pid]
        path = target/(pid+".flac")
        shutil.copyfile(p["master_path"], path)
        if sha256(path) != p["master_sha256"]:
            raise IOError("technical master mismatch")
        hashes[path.name] = p["master_sha256"]
        x, hz = sf.read(path, dtype="float32")
        if hz != RATE or x.ndim != 1 or len(x) != p["parent_n_samples_32k"]:
            raise ValueError("technical master layout")
        for v in group:
            v["master_path"] = str(path)
            k = v["start_sample_32k"]
            left += int(k == 0)
            right += int(k+SIZE == len(x))
            interior += int(k > 0 and k+SIZE < len(x))
        for b in BANDS:
            reference = band_view(x, hz, b, RATE)
            for row in group:
                k = row["start_sample_32k"]
                expected = reference[k:k+SIZE]
                diff = float(np.max(np.abs(read_ssl_window(row, b)-expected)))
                errors[str(b)] = max(diff, errors[str(b)])
                if diff > 1e-6:
                    raise ValueError(f"parent parity {b}: {diff}")
                # Check the same phase 40 samples later, away from a whole-window boundary.
                if k+SIZE+40 <= len(x):
                    shifted = dict(row, start_sample_32k=k+40)
                    if np.max(np.abs(read_ssl_window(shifted, b)-reference[k+40:k+40+SIZE])) > 1e-6:
                        raise ValueError("shifted read")
            # Independently validate a master cut on both sides with exactly 512 halo samples.
            k = SIZE+40
            cut = out/"boundary.flac"
            sf.write(cut, x[k-512:k+SIZE+512], RATE, subtype="PCM_24")
            trimmed = dict(group[0], start_sample_32k=k, block_start_sample_32k=k-512, master_path=str(cut))
            if np.max(np.abs(read_ssl_window(trimmed, b)-reference[k:k+SIZE])) > 1e-6:
                raise ValueError("boundary read")
            del reference
        records.extend(group)
        if time.monotonic()-start >= 55:
            log("technical_progress", count=len(records))
            start = time.monotonic()
    groups = {role: sorted({v["group_id"] for v in records if v["split"] == role})
              for role in ("train", "validation")}
    if (len(records) != 100 or len({v["window_id"] for v in records}) != 100
            or min(left, right, interior) == 0 or set(groups["train"]) & set(groups["validation"])):
        raise ValueError("reader coverage")
    ordered = sorted(records, key=lambda v: v["window_id"])
    digest = write_rows(bundle/"windows.jsonl", ordered)
    save(bundle/"acceptance.json", dict(scope="technical_only", samples=SIZE, count=len(records),
                                       windows_sha=digest, files=hashes, groups=groups, max_abs=errors,
                                       tones=checks, first=left, last=right, internal=interior))
    log("technical_end", count=len(records), parents=len(parents), max_abs=errors, first=left, last=right)


def localize(root, dest):
    receipt = read(root/"acceptance.json")
    if sha256(root/"windows.jsonl") != receipt["windows_sha"]:
        raise ValueError("changed reader cohort")
    (dest/"audio").mkdir(parents=True, exist_ok=True)
    for name, h in receipt["files"].items():
        if Path(name).name != name:
            raise ValueError("expected file basename")
        shutil.copyfile(root/"audio"/name, dest/"audio"/name)
        if sha256(dest/"audio"/name) != h:
            raise IOError("master transfer digest")
    records = list(rows(root/"windows.jsonl"))
    for r in records:
        r["master_path"] = str((dest/"audio"/Path(r["master_path"]).name).resolve())
    write_rows(dest/"windows.jsonl", records)
    for role, subset in (("train", "pretrain"), ("validation", "valid_0")):
        write_rows(dest/"manifest"/(subset+".jsonl"), (r for r in records if r["split"] == role))
    save(dest/"acceptance.json", receipt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "localize"])
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    (prepare if a.mode == "prepare" else localize)(a.root, a.out)
