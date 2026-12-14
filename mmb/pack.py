"""Write the 16 kHz frozen-encoder view in one sequential PCM array.

The reader receives opaque IDs, audio extents and boundary-only prompts for
the call-type task. Source targets and the scoring key are stored separately.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from .bandwidth import convert
from .io import log, read, rows, save, sha256, write_rows, reserve


def prepare(row):
    x, sr = sf.read(row["path"], dtype="float32", always_2d=True)
    if sr != row["rate"] or len(x) != row["frames"]:
        raise ValueError(row["id"])
    x = np.ascontiguousarray(x[:, row["channel"]], dtype="<f4")
    import hashlib
    if hashlib.sha256(x).hexdigest() != row["pcm_f32"]:
        raise ValueError("changed audio")
    if row["task"] == "species":
        x = x[:3*sr]
    v = convert(x, sr, 16000).astype("<f4", copy=False)
    if not np.isfinite(v).all():
        raise ValueError(row["id"])
    return v


def pack(root, out, workers):
    meta = read(root / "roles.json")
    if any(meta["catalogue"]["missing"].values()):
        raise ValueError("missing catalogue support")
    out.mkdir(exist_ok=True, parents=True)
    reserve(out, 5*2**30)
    manifest, training, scoring = [], [], []
    current = 0
    last = time.monotonic()
    with (out / "mono16.f32.part").open("wb") as pcm, ThreadPoolExecutor(workers) as pool:
        for task in ("species", "clips", "clicks", "field"):
            f = root / (task + ".jsonl")
            if sha256(f) != meta[task]:
                raise ValueError("cohort mismatch")
            data = [dict(r, task=task) for r in rows(f)]
            # Number of in-flight decoded WAVs is bounded, even under variable I/O latency.
            for k in range(0, len(data), workers*2):
                bunch = data[k:k + workers*2]
                for r, v in zip(bunch, pool.map(prepare, bunch)):
                    pcm.write(v)
                    base = dict(id=r["id"], task=task, offset=current, samples=len(v), rate=16000)
                    current += len(v)
                    if task == "field":
                        base["prompts"] = [[a["start"], a["end"]] for a in r["events"]]
                    manifest.append(base)
                    target = {k: r[k] for k in ("id", "task", "role", "version", "parent", "group", "label",
                              "fold", "linked", "joint", "roles", "archive", "toa_ns", "strict", "events",
                              "duration_ns", "coverage", "full_coverage_verified") if k in r
                              and not isinstance(r[k], dict)}
                    scoring.append(target)
                    if task == "clips" or (task == "clicks" and r.get("role") in ("train", "dev", "calibration")):
                        training.append(target)
                    elif task == "clicks" and r["archive"] == "W" and r["strict"]:
                        training.append(target)
                    if time.monotonic() - last > 55:
                        last = time.monotonic()
                        log("packing", task=task, count=len(manifest), samples=current)
            log("packed", task=task, count=len(data), samples=current)
        pcm.flush()
        os.fsync(pcm.fileno())
    os.replace(out / "mono16.f32.part", out / "mono16.f32")
    if current * 4 != (out / "mono16.f32").stat().st_size:
        raise IOError("truncated waveform pack")
    hashes = {name: write_rows(out / name, content) for name, content in (
        ("inputs.jsonl", manifest), ("source.jsonl", training), ("internal_key.jsonl", scoring))}
    hashes["mono16.f32"] = sha256(out / "mono16.f32")
    save(out / "audio.json", dict(hashes=hashes, roles_sha=sha256(root / "roles.json"),
                                  count=len(manifest), samples=current))
    log("finished", files=len(manifest), samples=current, sha=hashes["mono16.f32"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    pack(args.data, args.out, args.workers)
