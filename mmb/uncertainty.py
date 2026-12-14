"""Resample entire related groups with stable identities across encoders and rotations."""
from __future__ import annotations

import numpy as np


def draws(groups, rng=None, repetitions=10000):
    """Count draws in lexicographic order. Do not redraw undefined replicates."""
    levels = sorted(set(groups))
    if not levels:
        raise ValueError("no independent groups")
    if rng is None:
        rng = np.random.Generator(np.random.PCG64(2027))
    size = len(levels)
    indices = rng.integers(size, size=(repetitions, size))
    result = np.zeros((repetitions, size), np.int32)
    np.add.at(result, (np.arange(repetitions)[:, None], indices), 1)
    return levels, result


def finite(x):
    return float(x) if np.isfinite(x) else None


def interval(boot):
    samples = np.asarray(boot, dtype=float)
    usable = samples[np.isfinite(samples)]
    lo, hi = np.percentile(usable, [2.5, 97.5]) if len(usable) else (None, None)
    return dict(low=lo, high=hi, defined=len(usable), undefined=len(samples)-len(usable))


def ratio(x, y):
    x, y = np.broadcast_arrays(x, y)
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y != 0)
