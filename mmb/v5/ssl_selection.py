"""Extend fixed SSL supports from one eligible window pool.

Indices refer to a caller-owned, immutable global table. Supply the complete
source exclusion set, including unused and validation windows. All times and
widths are integer sample ticks at one rate. This module never reads audio,
fits a ranker or infers role permissions.
"""
from __future__ import annotations

import numpy as np


def _ids(values, name, size=None):
    a = np.asarray(values)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be an integer vector")
    if a.size and (a.min() < 0 or int(a.max()) > np.iinfo(np.int64).max):
        raise ValueError(f"invalid {name}")
    a = a.astype(np.int64, copy=False)
    if size is not None and a.size and a.max() >= size:
        raise ValueError(f"{name} out of range")
    if np.unique(a).size != a.size:
        raise ValueError(f"duplicate {name}")
    return a


def _window(ticks, width):
    t = np.asarray(ticks)
    if (not isinstance(width, (int, np.integer)) or isinstance(width, (bool, np.bool_))
            or width <= 0 or width > np.iinfo(np.int64).max):
        raise ValueError("invalid width")
    w = int(width)
    if t.ndim != 1 or t.dtype.kind not in "iu":
        raise ValueError("integer sample times required")
    if t.size and (int(t.min()) < np.iinfo(np.int64).min + w
                   or int(t.max()) > np.iinfo(np.int64).max - w):
        raise ValueError("time plus or minus width exceeds int64")
    return t.astype(np.int64, copy=False), w


def _keys(values, n):
    v = np.asarray(values)
    if v.shape != (n,) or v.dtype.kind not in "iuUS":
        raise ValueError("one integer or string key per window required")
    if v.dtype.kind in "US" and np.any(np.char.str_len(v) == 0):
        raise ValueError("empty group key")
    return v


def exclude_overlaps(candidates, excluded, timeline, ticks, width):
    """Drop all candidates intersecting a blocked interval on the same timeline.

    Intervals are half open. Apply the function repeatedly if separate exclusion
    checks are needed by sensor, location or campaign.
    """
    t, w = _window(ticks, width)
    keys = _keys(timeline, len(t))
    a = _ids(candidates, "candidates", len(t))
    b = _ids(excluded, "excluded", len(t))
    keep = np.ones(len(a), dtype=bool)
    order_a = np.argsort(keys[a], kind="stable")
    order_b = np.lexsort((t[b], keys[b]))
    ka, kb = keys[a[order_a]], keys[b[order_b]]
    common = np.intersect1d(ka, kb)
    for i, j, left, right in zip(np.searchsorted(ka, common),
                                 np.searchsorted(ka, common, side="right"),
                                 np.searchsorted(kb, common),
                                 np.searchsorted(kb, common, side="right")):
        rows = order_a[i:j]
        ref, query = t[b[order_b[left:right]]], t[a[rows]]
        keep[rows] = (np.searchsorted(ref, query - w, side="right")
                      == np.searchsorted(ref, query + w, side="left"))
    return a[keep]


def independent_intervals(candidates, timeline, ticks, width, *, seed=2027):
    """One common non-overlapping pool, with fixed random ties before ranking."""
    t, w = _window(ticks, width)
    keys = _keys(timeline, len(t))
    ids = np.sort(_ids(candidates, "candidates", len(t)))
    tie = np.random.Generator(np.random.PCG64(seed)).permutation(len(ids))
    by_time = ids[np.lexsort((tie, t[ids], keys[ids]))]
    keep = np.empty(len(ids), dtype=bool)
    previous, end = None, None
    for i, (key, start) in enumerate(zip(keys[by_time].tolist(), t[by_time].tolist())):
        keep[i] = take = (key != previous or start >= end)
        if take:
            previous, end = key, start + w
    return np.sort(by_time[keep])


def quotas(capacities, need):
    """Proportional integer counts in stratum order, using largest remainders."""
    v = np.asarray(capacities)
    if v.ndim != 1 or (v.size and (v.dtype.kind not in "iu" or v.min() < 0)):
        raise ValueError("invalid capacities")
    sizes = [int(k) for k in v]
    total = sum(sizes)
    if (not isinstance(need, (int, np.integer)) or isinstance(need, (bool, np.bool_))
            or not 0 <= need <= min(total, np.iinfo(np.int64).max)):
        raise ValueError("invalid budget")
    if not total:
        return np.zeros(len(sizes), dtype=np.int64)
    parts = [divmod(k * int(need), total) for k in sizes]
    counts = np.array([m for m, _ in parts], dtype=np.int64)
    order = sorted(range(len(sizes)), key=lambda i: -parts[i][1])
    counts[order[:int(need) - int(counts.sum())]] += 1
    return counts


def extend_support(core, original, candidates, strata, scores, budget):
    """Retain unique training IDs and fill a fixed total from eligible candidates.

    strata and scores align to candidates, in the given order. Stratum keys
    should sort in the desired tie order. Return the ordered support and pairs
    of (stratum, allocation). Neither the original recording nor the original
    validation slots are eligible for additions. Include both in original.
    """
    start = np.sort(_ids(core, "core"))
    old = _ids(original, "original")
    ids = _ids(candidates, "candidates")
    if np.setdiff1d(start, old).size or np.intersect1d(old, ids).size:
        raise ValueError("historical and extension populations are inconsistent")
    values = np.asarray(scores)
    if (values.shape != ids.shape or values.dtype.kind != "f"
            or not np.isfinite(values).all()):
        raise ValueError("one finite floating-point score per candidate required")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, (bool, np.bool_)):
        raise ValueError("integer budget required")
    names, group, sizes = np.unique(_keys(strata, len(ids)), return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    limits = quotas(sizes, int(budget) - len(start))
    order = np.lexsort((ids, -values, group))
    offset = np.cumsum(sizes, dtype=np.int64) - sizes
    row = group[order]
    accepted = order[np.arange(len(order), dtype=np.int64) - offset[row] < limits[row]]
    result = np.concatenate([start, np.sort(ids[accepted])])
    return result, list(zip(names.tolist(), limits.tolist()))
