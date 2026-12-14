"""Ranking primitives for the paired, fixed-roster internal sensitivity analysis."""
from __future__ import annotations

import numpy as np

from .uncertainty import finite, interval

BASE = frozenset(("hubert", "wav2vec2", "aves", "beats", "oceanbeats", "ssast_patch", "ssast_frame", "dasheng"))
COMPONENTS = ("D", "W", "O", "S", "K")
WEIGHTS = np.array([1, 1, 2, 4, 4])


def validate_roster(names):
    if len(names) != len(set(names)) or set(names) not in (BASE, BASE | {"birdaves", "eat"}):
        raise ValueError("incompatible encoder roster or reference model")


def ranks(values, descending=False):
    """Average ranks along the last axis. Missing one model invalidates the whole row."""
    v = np.asarray(values, float)
    x = -v if descending else v
    smaller = (x[..., :, None] > x[..., None, :]).sum(-1)
    equal = (x[..., :, None] == x[..., None, :]).sum(-1)
    out = 1. + smaller + (equal-1)/2.
    return np.where(np.isfinite(v).all(-1, keepdims=True), out, np.nan)


def score(component_ranks, include_field=True):
    x = np.asarray(component_ranks, float)
    if x.shape[-1] != 5:
        raise ValueError("expected D W O S K")
    if include_field:
        return (x @ WEIGHTS)/12.
    return (x[..., 0]+x[..., 1]+4*x[..., 3])/6.


def order(metrics, include_field=True):
    """Replicate x encoder x component, with optional leading axes."""
    places = ranks(np.swapaxes(metrics, -1, -2), descending=True).swapaxes(-1, -2)
    total = score(places, include_field)
    return places, total, ranks(total)


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite([a, b]).all():
        raise ValueError("incomplete pair comparison")
    i, j = np.triu_indices(len(a), k=1)
    u, v = np.sign(a[i]-a[j]), np.sign(b[i]-b[j])
    concordant = int(np.sum(u*v > 0))
    discordant = int(np.sum(u*v < 0))
    ties = int(np.sum(u*v == 0))
    den = np.sqrt(int(np.count_nonzero(u))*int(np.count_nonzero(v)))
    return dict(pairs=len(i), inversions=discordant, ties=ties,
                concordant=concordant, tau_b=(concordant-discordant)/den if den else None)


def shares(ranked):
    """Give 1/m to each member of a tied first place, using unrounded midranks."""
    winners = ranked == ranked.min(axis=-1, keepdims=True)
    n = winners.sum(-1, keepdims=True)
    return np.divide(winners, n, out=np.full(ranked.shape, np.nan), where=n > 0)


def positions(names, leave, boot):
    winner = shares(boot)
    results = []
    for i, name in enumerate(names):
        column = leave[:, i]
        good = column[np.isfinite(column)]
        valid = np.isfinite(winner[:, i])
        results.append(dict(model=name, leaveout_defined=len(good), leaveout_total=len(column),
                            best=float(good.min()) if len(good) else None,
                            worst=float(good.max()) if len(good) else None,
                            first_share=finite(winner[valid, i].mean()) if valid.any() else None,
                            **interval(boot[:, i])))
    return results
