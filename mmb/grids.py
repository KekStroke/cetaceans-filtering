"""Exclusive ownership on both native and 1.25 ms click grids."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .events import H

BLOCK = 2_500_000_000
STEP = BLOCK//2


@dataclass(frozen=True)
class Block:
    start: int
    duration: int
    left: int
    right: int


def blocks(ns):
    """Half-open ownership intervals. Integer ties belong to the earlier block."""
    if not isinstance(ns, int) or ns < 1:
        raise ValueError("invalid duration")
    n = 1+max(0, (ns-BLOCK+STEP-1)//STEP)
    starts = [j*STEP for j in range(n)]
    lengths = [min(BLOCK, ns-a) for a in starts]
    doubled = [2*a+d for a, d in zip(starts, lengths)]
    cuts = [0] + [(a+b)//4+1 for a, b in zip(doubled, doubled[1:])] + [ns]
    for a, d, left, right in zip(starts, lengths, cuts, cuts[1:]):
        if not 0 <= left-a < right-a <= d:
            raise ValueError("invalid overlapping blocks")
        yield Block(a, d, left-a, right-a)


@lru_cache(maxsize=2048)
def local_grid(first, stride, count, duration, left, right, native):
    all_centers = first+np.arange(count, dtype=np.int64)*stride
    c = all_centers[all_centers < duration]
    if native:
        ix = np.flatnonzero((c >= left) & (c < right))
        t = c[ix]
    else:
        t = np.arange((left+H-1)//H*H, right, H, dtype=np.int64)
        ix = None
        if not len(c):
            t = np.empty(0, np.int64)
    return c, t, ix


def file_grid(ns, axis, native=False):
    """Axis holds first centre, stride in ns and number on a padded block."""
    times, owner, local = [], [], []
    for i, b in enumerate(blocks(ns)):
        _, t, _ = local_grid(*axis, b.duration, b.left, b.right, native)
        times.append(b.start+t)
        owner.append(np.full(len(t), i, np.int32))
        local.append(np.arange(len(t), dtype=np.int32))
    t = np.concatenate(times)
    if (np.diff(t) <= 0).any() or (len(t) and (t[0] < 0 or t[-1] >= ns)):
        raise ValueError("nodes are not uniquely owned")
    if len(t) and not native and (len(t) != (ns+H-1)//H or t[0] != 0 or (np.diff(t) != H).any()):
        raise ValueError("common grid gap")
    return t, np.concatenate(owner), np.concatenate(local)
