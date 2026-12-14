"""Label-blind feature batches. A coordinate is always local to the real recording."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import time

import numpy as np
import torch

from .frozen import Frozen, RATE, valid_mask
from .io import log, read, reserve, rows, save, sha256, write_rows


@dataclass(frozen=True)
class Segment:
    offset: int
    length: int
    pad_left: int = 0


def clip_windows(offset, samples, width=RATE):
    """One symmetric short window or a regular sweep plus the right edge."""
    if samples <= 0:
        raise ValueError("empty signal")
    if samples <= width:
        yield Segment(offset, samples, (width-samples)//2)
        return
    step = width//10
    for first in range(0, samples-width+1, step):
        yield Segment(offset+first, width)
    if (samples-width) % step:
        yield Segment(offset+samples-width, width)


def to_batch(pcm, batch, width, device):
    x = np.zeros((len(batch), width), dtype=np.float32)
    index = np.zeros((2, len(batch)), dtype=np.int64)
    for i, r in enumerate(batch):
        lo, hi = r.pad_left, r.length + r.pad_left
        if not (r.offset >= 0 and 0 <= lo < hi <= width and r.offset+r.length <= len(pcm)):
            raise ValueError("sample outside input")
        x[i, lo:hi] = pcm[r.offset:r.offset+r.length]
        index[:, i] = (lo, hi)
    return (torch.from_numpy(x).to(device), *torch.from_numpy(index).to(device).unbind())


@torch.no_grad()
def pooled(net, pcm, segments, width, batch_size=128, normalize=True, min_fallback=False):
    device = next(net.parameters()).device
    centers = net.axis.centers(width, device)
    values, flags = [], []
    last = time.monotonic()
    for offset in range(0, len(segments), batch_size):
        batch = segments[offset:offset+batch_size]
        x, first, stop = to_batch(pcm, batch, width, device)
        mask, empty = valid_mask(centers, first, stop)
        features = net(x, first, stop)
        y = (features * mask[:, None, :, None]).sum(2) / mask.sum(1)[:, None, None]
        if min_fallback and empty.any():
            # Species without a centre are processed again at minimum valid width.
            if first[empty].any() or (stop[empty] > net.axis.minimum).any():
                raise ValueError("unsupported species fallback")
            y[empty] = net(x[empty, :net.axis.minimum], first[empty], stop[empty])[:, :, 0]
        if normalize:
            y = torch.nn.functional.normalize(y, p=2, dim=-1, eps=1e-8)
        if not y.isfinite().all():
            raise FloatingPointError("bad feature")
        values.append(y.cpu().numpy())
        flags.append(empty.cpu().numpy())
        if time.monotonic()-last >= 55:
            log("pooling", model=net.name, examples=offset+len(batch), total=len(segments))
            last = time.monotonic()
    return np.concatenate(values), np.concatenate(flags)


class Inputs:
    def __init__(self, root):
        self.root = Path(root)
        meta = read(self.root / "audio.json")
        if sha256(self.root / "inputs.jsonl") != meta["hashes"]["inputs.jsonl"]:
            raise ValueError("input mismatch")
        self.index = list(rows(self.root / "inputs.jsonl"))
        self.pcm = np.memmap(self.root / "mono16.f32", mode="r", dtype="<f4")
        if len(self.index) != meta["count"] or len(self.pcm) != meta["samples"]:
            raise ValueError("truncated inputs")
        if len(set(i["id"] for i in self.index)) != len(self.index):
            raise ValueError("nonunique IDs")

    def records(self, task):
        return [r for r in self.index if r["task"] == task]


def save_array(path, data):
    # Never depend on a pickle to restore predictions.
    reserve(path.parent, data.nbytes)
    stage = path.with_suffix(".part")
    with stage.open("wb") as f:
        np.save(f, data, allow_pickle=False)
    if np.load(stage, mmap_mode="r").shape != data.shape:
        raise IOError("failed array readback")
    os.replace(stage, path)
    return sha256(path)


def extract(net, inputs, task, out):
    start = time.monotonic()
    spans, index = [], []
    for r in inputs.records(task):
        lo = len(spans)
        if task == "species":
            spans.append(Segment(r["offset"], min(r["samples"], 3*RATE)))
        elif task == "clips":
            spans.extend(clip_windows(r["offset"], r["samples"]))
        else:
            raise ValueError(task)
        index.append(dict(id=r["id"], start=lo, stop=len(spans)))
    expected = len(spans)*4*768*4
    reserve(out, expected)
    log("pool_start", task=task, model=net.name, windows=len(spans), bytes=expected)
    species = task == "species"
    features, fallback = pooled(net, inputs.pcm, spans, RATE * (3 if species else 1),
                                normalize=not species, min_fallback=species)
    out.mkdir(parents=True, exist_ok=True)
    result = dict(model=net.name, task=task, shape=list(features.shape),
                  fallback=np.flatnonzero(fallback).tolist(), axis=vars(net.axis),
                  inputs=sha256(inputs.root / "audio.json"), files=net.checksums,
                  index_sha=write_rows(out/"index.jsonl", index),
                  features_sha=save_array(out/"features.npy", features),
                  seconds=time.monotonic()-start)
    save(out/"receipt.json", result)
    log("pool_end", model=net.name, task=task, fallback=int(fallback.sum()), seconds=result["seconds"])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("tasks", choices=("species", "clips"), nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--passed", type=Path, required=True)
    args = ap.parse_args()
    protocol = read(Path(__file__).with_name("protocol.json"))
    passed = read(args.passed)["results"]
    data = Inputs(os.environ["MMB_AUDIO"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {}
    for name in args.models or protocol["frozen_public_set"]:
        if name not in passed:
            raise ValueError(f"adapter not verified: {name}")
        model = Frozen(args.root, name).cuda()
        if model.checksums != passed[name]["files"]:
            raise ValueError("weights changed")
        results[name] = {}
        for task in args.tasks:
            dest = args.out/task/name
            dest.mkdir(exist_ok=True, parents=True)
            results[name][task] = extract(model, data, task, dest)
            save(args.out/"features.json", results)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    log("feature_end", models=len(results), tasks=args.tasks)


if __name__ == "__main__":
    main()
