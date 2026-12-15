"""Frozen animal2vec probes on the full common 16 kHz clips and whistles.

No roles, labels or test scores are consumed here. Both arms use the identical
input grids, context and valid-centre rule. The 32 kHz grid is interpolation.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from mmb.bandwidth import convert
from mmb.io import log, read, reserve, rows, save, sha256, write_rows


def on_grid(pcm, offset, length):
    if not (0 <= offset < len(pcm) and 0 < length <= len(pcm) - offset):
        raise ValueError("out-of-bounds recording")
    count = min(length, 48000)
    wave = convert(pcm[offset : offset + count], 16000, 32000)
    if len(wave) != 2 * count or not np.isfinite(wave).all():
        raise ValueError("invalid clock or waveform")
    x = np.zeros(96000, dtype=np.float32)
    x[: len(wave)] = wave
    return x, len(wave)


def embed(net, spans, pcm, dest, name, task, pack, batch=12):
    from mmb.features import save_array
    from mmb.student import DEPTHS

    start = last = time.monotonic()
    if len(spans) != {"whistle": 13954, "species": 1579}[task] or batch <= 0:
        raise ValueError("unexpected input set")
    dest.mkdir(parents=True, exist_ok=False)
    reserve(dest, 4 * 1024 * len(spans) * 4)
    log("embedding", task=task, name=name, examples=len(spans), batch=batch)
    features = np.empty((len(spans), 4, 1024), dtype=np.float32)
    fallback = []
    for i in range(0, len(spans), batch):
        chunk = spans[i : i + batch]
        waves, lengths = zip(*(on_grid(pcm, start, n) for _, start, n in chunk))
        values, counts, edges = net.pool(np.stack(waves), lengths)
        if (
            values.shape != (len(chunk), 4, 1024)
            or min(counts) < 1
            or len(edges) != len(chunk)
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid pooled vectors")
        features[i : i + len(chunk)] = values
        fallback.extend(i + j for j, flag in enumerate(edges) if flag)
        if time.monotonic() - last > 55:
            log("embedding", task=task, done=i + len(chunk), total=len(spans), errors=0)
            last = time.monotonic()
    if np.any(features.std(0).mean(-1) < 1e-9):
        raise ValueError("invariant depth")
    digest = save_array(dest / "features.npy", features)
    proof = dict(
        model=name,
        task=task,
        pack=pack,
        checkpoint=net.digest,
        depths=list(DEPTHS),
        shape=list(features.shape),
        rate=16000,
        grid=32000,
        features=digest,
        features_sha=digest,
        fallback=fallback,
        seconds=time.monotonic() - start,
        axis=net.clock,
    )
    if task == "species":
        index = (dict(id=k, start=i, stop=i + 1) for i, (k, _, _) in enumerate(spans))
        proof["index_sha"] = write_rows(dest / "index.jsonl", index)
    save(dest / "receipt.json", proof)
    log("pooled", task=task, name=name, seconds=proof["seconds"], fallback=len(fallback), errors=0)
    return sha256(dest / "receipt.json")


def run(arm, audio, view, digest, checkpoint, pack_hash, out):
    import torch

    from mmb.features import Inputs
    from mmb.student import Student

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    label = {"A": "a_uniform", "B": "b_active"}[arm]
    h = read(audio / "audio.json")
    if sha256(audio / "mono16.f32") != h["hashes"]["mono16.f32"]:
        raise ValueError("species pack mismatch")
    inputs = Inputs(audio)
    sp = [(r["id"], r["offset"], r["samples"]) for r in inputs.records("species")]
    if sha256(view / "pack.json") != pack_hash:
        raise ValueError("whistle pack mismatch")
    lock = read(view / "pack.json")
    if (
        sha256(view / "samples.jsonl") != lock["samples"]
        or sha256(view / "audio16000.f32") != lock["files"]["audio16000.f32"]
    ):
        raise ValueError("changed whistle samples")
    wh = [(i, *r["16000"]) for i, r in enumerate(rows(view / "samples.jsonl"))]
    if len(wh) != lock["unique"]:
        raise ValueError("whistle count mismatch")
    wave = np.memmap(view / "audio16000.f32", dtype="<f4", mode="r")
    net = Student(checkpoint, 20000, digest=digest)
    species = embed(
        net,
        sp,
        inputs.pcm,
        out / "species" / "P8_D8",
        "P8_D8",
        "species",
        sha256(audio / "audio.json"),
    )
    whistle = embed(net, wh, wave, out / "whistle" / label, label, "whistle", pack_hash)
    save(
        out / "verified.json",
        dict(arm=arm, species=species, whistle=whistle, checkpoint=net.digest),
    )
    log("transfer_complete", arm=arm, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("A", "B"))
    p.add_argument("audio", type=Path)
    p.add_argument("view", type=Path)
    p.add_argument("digest")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("pack_hash")
    options = p.parse_args()
    run(**vars(options), out=Path(os.environ["MMB_OUT"]))
