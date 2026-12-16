"""Compact block-indexed frozen features. Anchor labels on the entire file grid."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch

from .features import Segment, to_batch
from .grids import blocks, local_grid, file_grid
from .head import coordinates, nearest
from .io import log, read, rows, sha256


def routes(root, audio):
    check = read(root/"route.json")
    if (sha256(root/"route.jsonl") != check["route"] or sha256(audio.root/"audio.json") != check["base"]
            or sha256(audio.root/"source.jsonl") != read(audio.root/"audio.json")["hashes"]["source.jsonl"]):
        raise ValueError("route checksum")
    routing = {r["id"]: r for r in rows(root/"route.jsonl") if r["task"] == "clicks"}
    labels = {r["id"]: r["toa_ns"] for r in rows(audio.root/"source.jsonl") if r["task"] == "clicks"}
    records = [dict(x, **routing[x["id"]]) for x in audio.records("clicks")]
    if len(records) != len(routing) or len(records) != 120:
        raise ValueError("click input coverage")
    for r in records:
        allowed = r.get("role") in ("train", "dev", "calibration") or (
            r["archive"] == "W" and r["strict"])
        if (r["id"] in labels) != allowed:
            raise ValueError("non-source labels")
    return records, labels


def source_split(records, source, rotation):
    if (source == "D" and rotation != 0) or not 0 <= rotation < 10:
        raise ValueError("source rotation")
    split = {role: [] for role in ("train", "dev", "calibration", "test", "transfer", "night")}
    for r in records:
        if r.get("role") == "night":
            role = "night"
        elif r["archive"] == source:
            role = r["role"] if source == "D" else r["roles"][rotation]
            if role == "excluded":
                continue
            if source == "W" and not r["strict"] and role != "test":
                raise ValueError("exceptional recording outside test")
        elif source == "W" and r["role"] != "test":
            continue
        else:
            role = "transfer"
        split[role].append(r["id"])
    if not all(split[k] for k in ("train", "dev", "calibration", "test", "transfer")):
        raise ValueError("incomplete split")
    if len(split["transfer"]) != (38 if source == "D" else 8):
        raise ValueError("wrong transfer cohort")
    return split


@dataclass
class Bank:
    x: torch.Tensor
    records: list
    spans: dict
    geometry: list
    axis: tuple


@torch.no_grad()
def encode(net, audio, records, batch_size=96):
    device = next(net.parameters()).device
    count = len(net.axis.centers(40000))
    axis = (round(net.axis.first*62_500), round(net.axis.stride*62_500), count)
    spans, segments, geometry = {}, [], []
    for r in records:
        left = len(segments)
        for b in blocks(r["duration_ns"]):
            first = b.start//62_500
            segments.append(Segment(r["offset"]+first, min(40000, r["samples"]-first)))
            geometry.append((b.duration, b.left, b.right))
        spans[r["id"]] = (left, len(segments))
    shape = len(segments), 4, count, 768
    required = 4 * int(np.prod(shape))
    if required + 8*2**30 > torch.cuda.mem_get_info()[0]:
        raise RuntimeError(f"insufficient GPU reserve for {required} bytes")
    data = torch.empty(shape, device=device, dtype=torch.float32)
    log("click_encode", model=net.name, blocks=len(segments), bytes=required)
    start = last = time.monotonic()
    for j in range(0, len(segments), batch_size):
        x, first, stop = to_batch(audio.pcm, segments[j:j+batch_size], 40000, device)
        values = net(x, first, stop)
        if not values.isfinite().all():
            raise FloatingPointError("invalid click feature")
        data[j:j+len(x)].copy_(values)
        if time.monotonic()-last > 55:
            last = time.monotonic()
            log("click_progress", blocks=j+len(x), total=len(segments))
    log("click_ready", seconds=time.monotonic()-start, shape=shape)
    return Bank(data, records, spans, geometry, axis)


class Nodes:
    """Reuse positional arrays for blocks with identical valid lengths and ownership."""
    def __init__(self, bank, labels, native):
        self.bank, self.native = bank, native
        device = bank.x.device
        unique = list(dict.fromkeys(bank.geometry))
        lookup = {v: i for i, v in enumerate(unique)}
        code = np.array([lookup[g] for g in bank.geometry])
        self.code = torch.from_numpy(code).to(device)
        grid = [local_grid(*bank.axis, *g, native) for g in unique]
        n = bank.axis[2] if native else max(len(t) for _, t, _ in grid)
        valid = np.zeros((len(unique), n), dtype=bool)
        sizes = np.zeros(len(unique), np.int64)
        ix = np.zeros_like(valid, dtype=np.int64)
        z = np.zeros((*valid.shape, 16), np.float32) if not native else None
        for i, (c, t, owned) in enumerate(grid):
            sizes[i] = len(c)
            if native:
                valid[i, owned] = True
            elif len(t):
                valid[i, :len(t)] = True
                ix[i, :len(t)], z[i, :len(t)] = coordinates(c, t, unique[i][0])
        if not sizes.min():
            raise ValueError("block without a native centre")
        self.valid_cpu = valid
        self.code_cpu = code
        self.sizes = torch.from_numpy(sizes[code])
        self.full = bank.x.shape[2]
        self.valid = torch.from_numpy(valid).to(device)
        self.ix = None if native else torch.from_numpy(ix).to(device)
        self.z = None if native else torch.from_numpy(z).to(device)
        y = np.zeros((len(code), n), np.float32)
        self.times = {}
        self.positive, self.total = {}, {}
        for r in bank.records:
            name = r["id"]
            a, b = bank.spans[name]
            t, owner, loc = file_grid(r["duration_ns"], bank.axis, native)
            if len(t) != int(valid[code[a:b]].sum()):
                raise ValueError("nodes counted twice")
            self.times[name] = t
            self.total[name] = len(t)
            if name in labels:
                if len(t):
                    pv = nearest(t, np.asarray(labels[name], np.int64))
                    which = a+owner[pv]
                    if native:
                        local = np.array([grid[code[k]][2][j] for k, j in zip(which, loc[pv])], dtype=np.int64)
                    else:
                        local = loc[pv]
                    y[which, local] = 1
                self.positive[name] = int(y[a:b].sum())
        self.y = torch.from_numpy(y).to(device)

    def weight(self, names):
        positives = sum(self.positive[k] for k in names)
        negatives = sum(self.total[k] for k in names)-positives
        if not positives or not negatives:
            raise ValueError("both source-train classes required")
        return min(50, negatives/positives)

    def indices(self, names):
        return torch.cat([torch.arange(*self.bank.spans[name]) for name in names])

    def forward(self, model, batch, depth):
        lens = self.sizes[batch]
        if int(lens.min()) == self.full:
            lens = None
        batch = batch.to(self.bank.x.device)
        code = self.code[batch]
        x = self.bank.x[batch, depth]
        pred = model(x, None if self.native else self.ix[code],
                     None if self.native else self.z[code], lengths=lens)
        return pred, self.y[batch], self.valid[code]

    @torch.no_grad()
    def predict(self, model, depth, names, batch_size=96):
        model.eval()
        ids = self.indices(names)
        logits = []
        for batch in ids.split(batch_size):
            z, _, _ = self.forward(model, batch, depth)
            valid = self.valid_cpu[self.code_cpu[batch.numpy()]]
            logits.append(z.cpu().numpy()[valid])
        z = np.concatenate(logits)
        if not np.isfinite(z).all() or len(z) != sum(self.total[i] for i in names):
            raise ValueError("incomplete logits")
        parts = np.split(z, np.cumsum([self.total[n] for n in names])[:-1])
        return dict(zip(names, parts))
