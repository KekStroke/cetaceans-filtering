"""Blind 160 ms cells on the BEATs clock and central-token comparisons."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

from .grids import blocks
from .io import log, reserve, save, sha256, write_rows

CELL = 160_000_000
FRAME = 10_000_000
HALF = CELL // 2
SUPPORT = 16 * FRAME + 15_000_000
PATCH = (SUPPORT//2, CELL, 15)
STEP_NS = 62_500
SLOTS = 16
# Round first and stride independently, exactly as in clickdata.encode.
WHISTLE = (round(600*1e9/44100), round(960*1e9/44100), 1+(110250-1200)//960)


@lru_cache(maxsize=8192)
def interior(axis, duration, left, right):
    """All valid tokens must fit in the *observed* part of the owning block."""
    first, step, n = axis
    if step not in (20_000_000, 40_000_000, CELL) and axis != WHISTLE:
        raise ValueError("unsupported timing stride")
    if step == CELL and axis != PATCH:
        raise ValueError("a new reference grid requires an explicit alignment check")
    centers = first + step*np.arange(n, dtype=np.int64)
    centers = centers[centers < duration]
    valid, counts = [], [0, 0, 0]
    for j in range(1, PATCH[2]-1):
        c = PATCH[0] + j*CELL
        a, b = c-HALF, c+HALF
        if (c+CELL >= duration or a < left or b > right or
                c-SUPPORT//2 < 0 or c+SUPPORT//2 > duration):
            counts[0] += 1
            continue
        js = np.flatnonzero((centers >= a) & (centers < b))
        # The non-divisor clock gives 7 or 8 centres. Check the exact
        # half-open lattice count, including the phase of the first centre.
        expected = (b-first+step-1)//step - (a-first+step-1)//step
        if not expected or len(js) != expected:
            counts[1] += 1
            continue
        # np.argmin returns the first (left) centre in a tie.
        local = int(js[np.argmin(abs(centers[js]*2-a-b))])
        valid.append((a, b, j, local, int(centers[local])-c))
        counts[2] += 1
    return valid, counts


def coordinates(bank):
    cells, coverage = [], {}
    for r in bank.records:
        if r.get("role") == "night" or (r["archive"] == "W" and not r["strict"]):
            continue
        base = bank.spans[r["id"]][0]
        count = np.zeros(3, dtype=np.int64)
        for j, block in enumerate(blocks(r["duration_ns"])):
            candidates, detail = interior(bank.axis, block.duration, block.left, block.right)
            count += detail
            for a, b, patch, token, delta in candidates:
                cells.append(dict(id=r["id"], start=block.start+a, end=block.start+b,
                                  block=base+j, origin=block.start, patch=patch, token=token, delta=delta))
        coverage[r["id"]] = dict(outside=int(count[0]), missing_centers=int(count[1]), kept=int(count[2]))
    if len(coverage) != 76 or not cells:
        raise ValueError("timing coverage")
    return cells, coverage


def truth(cells, labels):
    """Use half-open physical cells. Annotation availability does not filter features."""
    labels = np.sort(np.asarray(labels, dtype=np.int64))
    a = np.array([c["start"] for c in cells], dtype=np.int64)
    b = np.array([c["end"] for c in cells], dtype=np.int64)
    if np.any(b <= a) or np.any(a[1:] < b[:-1]):
        raise ValueError("overlapping or nonpositive timing cells")
    i, j = np.searchsorted(labels, a), np.searchsorted(labels, b)
    quarter = np.full(len(a), -1, np.int8)
    valid = j-i == 1
    quarter[valid] = (4*(labels[i[valid]]-a[valid]))//(b[valid]-a[valid])
    return quarter, dict(n0=int((i == j).sum()), n1=int(valid.sum()), n2plus=int((j-i >= 2).sum()),
                         annotations=len(labels), covered=int((j-i).sum()),
                         quarters=np.bincount(quarter[valid], minlength=4).tolist())


def extract(bank, audio, model, out):
    import torch
    from .features import Segment, to_batch
    from .frozen import Fbank

    cells, coverage = coordinates(bank)
    log("timing_begin", model=model, cells=len(cells))
    out.mkdir(parents=True, exist_ok=True)
    is_patch = bank.axis == PATCH
    reserve(out, len(cells)*(4*768+(2048 if is_patch else 0))*4)
    files = {"cells.jsonl": write_rows(out/"cells.jsonl", cells)}
    z = np.lib.format.open_memmap(out/"tokens.npy", mode="w+", dtype=np.float32, shape=(len(cells), 4, 768))
    device = bank.x.device
    for k in range(0, len(cells), 2048):
        chunk = cells[k:k+2048]
        u = torch.as_tensor([r["block"] for r in chunk], device=device)
        v = torch.as_tensor([r["token"] for r in chunk], device=device)
        z[k:k+len(chunk)] = bank.x[u, :, v].cpu().numpy()
    z.flush()
    files["tokens.npy"] = sha256(out/"tokens.npy")
    if is_patch:
        grouped = defaultdict(list)
        flags = {r["id"]: r for r in bank.records}
        for i, r in enumerate(cells):
            grouped[r["block"]].append((i, r))
        keys = list(grouped)
        fb = Fbank(model in ("beats", "oceanbeats", "ocean2")).to(device)
        patches = np.lib.format.open_memmap(out/"input.npy", mode="w+", dtype=np.float32,
                                           shape=(len(cells), SLOTS*128))
        for k in range(0, len(keys), 96):
            spans, destinations, ix, frames = [], [], [], []
            for idx, block in enumerate(keys[k:k+96]):
                item = grouped[block][0][1]
                r = flags[item["id"]]
                start = item["origin"]//STEP_NS
                spans.append(Segment(r["offset"]+start, min(40_000, r["samples"]-start)))
                for i, pt in grouped[block]:
                    destinations.append(i)
                    ix.append(idx)
                    frames.append(pt["patch"]*SLOTS)
            x = to_batch(audio.pcm, spans, 40000, device)[0]
            features = fb(x)
            if model in ("eat", "aves2bio", "aves2sl", "aves2all"):
                features = (features*(2*4.5689974)-4.2677393+4.268)/(2*4.569)
            frames = torch.as_tensor(frames, device=device)[:, None] + torch.arange(SLOTS, device=device)
            block_idx = torch.as_tensor(ix, device=device)[:, None]
            values = features[block_idx, frames].reshape(len(ix), -1)
            if not torch.isfinite(values).all():
                raise ValueError("invalid filterbank")
            patches[destinations] = values.cpu().numpy()
        patches.flush()
        files["input.npy"] = sha256(out/"input.npy")
    save(out/"timing.json", dict(cells=len(cells), by_file=coverage, files=files, model=model, axis=bank.axis))
    log("timing_end", model=model, cells=len(cells))
