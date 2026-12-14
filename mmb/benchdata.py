"""Stage an indexed throughput test. These samples are never a training release."""
from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
import time

import soundfile as sf

from .io import key, log, read, reserve, rows, save, sha256, write_rows

N = 80000
RELEASE = "ssl300-random-v2"


def collect(folder, role):
    report = read(folder/"verified-counts.json")
    src = folder/(role+".jsonl")
    if sha256(src) != report["digests"][role]:
        raise ValueError("acquisition digest changed")
    for r in rows(src):
        if (r["split"] != role or r["clipped"] or r["master_hz"] != 32000 or
                r["high_to_low_db_median"] is None or r["high_to_low_db_median"] < -45):
            continue
        for i in r["starts"]:
            yield key(RELEASE, r["parent_id"], r["channel"], i), r, i


def piece(record, file, starts):
    pos = record["block_start_sample_32k"]
    left = max(0, min(starts)-512)
    right = min(record["parent_n_samples_32k"], max(starts)+N+512)
    if not pos <= left < right <= record["block_stop_sample_32k"] or left % 4:
        raise ValueError("partial block")
    p = Path(record["master_path"])
    if sha256(p) != record["master_sha256"]:
        raise ValueError("source master changed")
    a = hashlib.sha256()
    with sf.SoundFile(p) as src, sf.SoundFile(file, "w", 32000, 1, "PCM_24") as out:
        src.seek(left-pos)
        count = right-left
        while count:
            data = src.read(min(count, 2**19), dtype="int32")
            if not len(data):
                raise IOError("source ended early")
            out.write(data)
            count -= len(data)
            a.update(data)
    b = hashlib.sha256()
    with sf.SoundFile(file) as src:
        for data in src.blocks(blocksize=2**19, dtype="int32"):
            b.update(data)
    if a.digest() != b.digest():
        raise IOError("repack diff")
    return left, sha256(file)


def run(base, names, out):
    bundle = out/"throughput"
    (bundle/"audio").mkdir(parents=True, exist_ok=True)
    index = []
    files = {}
    start = time.monotonic()
    for role, size in (("train", 3200), ("validation", 80)):
        data = defaultdict(list)
        for name in names:
            for uid, rec, offset in collect(base/name, role):
                data[rec["family"]].append((uid, rec, offset))
        if len(data) != 2:
            raise ValueError("two families required")
        for family, candidates in data.items():
            by_parent = defaultdict(list)
            for uid, rec, offset in sorted(candidates, key=lambda r: key("speed", r[0]))[:size]:
                by_parent[rec["parent_id"]].append((uid, rec, offset))
            if sum(map(len, by_parent.values())) != size:
                raise ValueError("not enough windows")
            for pid, group in by_parent.items():
                reserve(out, 2**31)
                name = pid+".flac"
                if name in files:
                    raise ValueError("shared parent")
                dest = bundle/"audio"/name
                record = group[0][1]
                left, files[name] = piece(record, dest, [t for _, _, t in group])
                for uid, r, off in group:
                    common = {k: r[k] for k in ("family", "split", "stratum", "parent_id", "group_id",
                              "source_uri", "revision", "source_sha256", "channel", "parent_n_samples_32k")}
                    index.append(dict(common, master_path=str(dest), window_id=uid, master_hz=32000,
                                      block_start_sample_32k=left, n_samples_32k=N, eligible_max_hz=32000,
                                      start_sample_32k=off, scope="throughput_only"))
                if time.monotonic()-start > 55:
                    log("progress", parents=len(files), windows=len(index))
                    start = time.monotonic()
    groups = {role: {r["group_id"] for r in index if r["split"] == role} for role in ("train", "validation")}
    if groups["train"] & groups["validation"] or len({r["window_id"] for r in index}) != 6560:
        raise ValueError("overlapping throughput probe")
    # Homogeneous batches of four per source for source-level validation loss.
    cohort = sorted(index, key=lambda x: (x["family"], x["window_id"]))
    h = write_rows(bundle/"windows.jsonl", cohort)
    receipt = dict(scope="throughput_only", files=files, windows_sha=h, train=6400, validation=160,
                   bytes=sum((bundle/"audio"/f).stat().st_size for f in files))
    save(bundle/"acceptance.json", receipt)
    log("throughput_ready", parents=len(files), windows=h, size=receipt["bytes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("strata", nargs="+")
    args = p.parse_args()
    run(args.base, args.strata, args.out)
