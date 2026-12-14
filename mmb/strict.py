"""Extract expert prompts before filtering. Adjacent calls cannot leak across a cut."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from .bandwidth import convert
from .owner import owner
from .io import log, read, rows, save, sha256, write_rows

NS = 10**9


def slice_samples(a, b, hz):
    """Samples whose timestamps are in the half-open annotated interval."""
    return (a*hz+NS-1)//NS, (b*hz+NS-1)//NS


def prompts(events):
    for i, a in enumerate(events):
        yield "event", [i], a["start"], a["end"]
    # Emit atomic slices with precisely two simultaneous events, without reading labels.
    # A third overlapping interval must not leak into either of its neighbours.
    cuts = sorted({e[k] for e in events for k in ("start", "end")})
    for start, end in zip(cuts, cuts[1:]):
        active = [i for i, e in enumerate(events) if e["start"] <= start and e["end"] >= end]
        if len(active) == 2:
            yield "pair", active, start, end


def pack(root, out):
    if sha256(root/"field.jsonl") != read(root/"roles.json")["field"]:
        raise ValueError("changed field input")
    lengths = []
    start = time.monotonic()
    offset = 0
    with (out/"strict.f32").open("wb") as f:
        for r in rows(root/"field.jsonl"):
            if sha256(Path(r["path"])) != r["sha256"]:
                raise ValueError("changed recording")
            wave, fs = sf.read(r["path"], dtype="float32", always_2d=True)
            for task, idx, a, b in prompts(r["events"]):
                lo, hi = slice_samples(a, b, fs)
                if hi <= lo or lo < 0 or hi > len(wave):
                    raise ValueError("empty or invalid prompt")
                audio = convert(wave[lo:hi, r["channel"]], fs, 16000).astype("<f4")
                if not np.isfinite(audio).all():
                    raise ValueError("invalid slice")
                f.write(audio)
                lengths.append(dict(id=r["id"], indices=idx, kind=task, start=a, end=b, offset=offset,
                                    samples=len(audio), original_begin=lo, original_end=hi, rate=16000))
                offset += len(audio)
            if time.monotonic()-start >= 55:
                log("prompts", count=len(lengths))
                start = time.monotonic()
    n_events = sum(v["kind"] == "event" for v in lengths)
    if n_events != owner()["events"] or (out/"strict.f32").stat().st_size != offset*4:
        raise ValueError("prompt coverage")
    meta = dict(events=n_events, pairs=len(lengths)-n_events, samples=offset,
                hashes={"strict.f32": sha256(out/"strict.f32"),
                        "strict.jsonl": write_rows(out/"strict.jsonl", lengths)})
    save(out/"strict.json", meta)
    log("strict_end", **meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roles", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    pack(a.roles, a.out)
