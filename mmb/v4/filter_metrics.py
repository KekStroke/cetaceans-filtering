"""Exact marked durations and paired date-level inference for a locked ranking."""

from __future__ import annotations

import numpy as np

from .filter_roles import RATE, SIZE, WHALES, require

TAXA = {
    "cetacean": WHALES,
    "non_orca": WHALES[1:],
    "all_animals": (*WHALES, "sea lion"),
    **{s: (s,) for s in (*WHALES, "sea lion")},
}
REFERENCES = ("uniform300", "expected", "rms", "activity")
REPLICATES = 10000


def duration(starts, spans):
    """Half-open union of marks, plus nesting in any *single* original annotation."""
    starts = np.asarray(starts, np.int64)
    marks = np.zeros((len(starts), len(TAXA)), np.int32)
    full = np.zeros(marks.shape, bool)
    for col, taxa in enumerate(TAXA.values()):
        merged = []
        for lo, hi, name in sorted(spans):
            if name not in taxa or hi <= lo:
                continue
            full[:, col] |= (lo <= starts) & (starts + SIZE <= hi)
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        for lo, hi in merged:
            marks[:, col] += np.maximum(
                0, np.minimum(hi, starts + SIZE) - np.maximum(lo, starts)
            ).astype(np.int32)
    require((marks <= SIZE).all() and (marks[full] == SIZE).all(), "union geometry")
    return marks, full


def ratios(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def uncertainty(all_rows, n):
    leave = all_rows[1 : n + 1]
    boot = all_rows[n + 1 :]
    ok = boot[np.isfinite(boot)]

    def val(v):
        return float(v) if np.isfinite(v) else None

    ci = np.percentile(ok, [1.25, 2.5, 97.5, 98.75]) if len(ok) else [np.nan] * 4
    return dict(
        estimate=val(all_rows[0]),
        ci95=[val(ci[1]), val(ci[2])],
        ci975=[val(ci[0]), val(ci[3])],
        defined=len(ok),
        replicates=len(boot),
        groups=n,
        defined_leave=int(np.isfinite(leave).sum()),
        min_leave=val(np.nanmin(leave)) if np.isfinite(leave).any() else None,
        max_leave=val(np.nanmax(leave)) if np.isfinite(leave).any() else None,
        positive_leave=float(np.mean(leave > 0)),
    )


def evaluate_dates(table, names):
    """Columns are selected seconds and then marked seconds for each method."""
    x = np.asarray(table, np.float64)
    n = len(x)
    require(
        x.shape == (n, len(names) + 1)
        and n > 0
        and np.isfinite(x).all()
        and (x >= 0).all()
        and (x[:, 1:] <= x[:, :1] + 1e-7).all()
        and x[:, 0].sum() > 0,
        "day table",
    )
    total = x.sum(axis=0)
    rng = np.random.Generator(np.random.PCG64(2027))
    results = [total[None, :], total[None, :] - x]
    for j in range(0, REPLICATES, 128):
        w = rng.integers(n, size=(min(REPLICATES - j, 128), n))
        results.append(x[w].sum(axis=1))
    sample = np.concatenate(results)
    fraction = {s: ratios(sample[:, 1 + i], sample[:, 0]) for i, s in enumerate(names)}
    base = fraction["ranked300"]
    out = {}
    for name in REFERENCES:
        target = fraction[name]
        out[name] = dict(
            difference=uncertainty(base - target, n), ratio=uncertainty(ratios(base, target), n)
        )
    return out


def decision(pairs, positive_days):
    def enough(s):
        x = pairs[s]["difference"]
        return positive_days >= 5 and x["defined"] >= 0.95 * x["replicates"] and x["groups"] > 0

    def practical(s):
        p = pairs[s]["difference"]
        return (
            pairs[s]["ratio"]["estimate"] >= 1.25
            and p["ci95"][0] > 0
            and p["positive_leave"] >= 0.8
        )

    primary = REFERENCES[:2]
    cheap = REFERENCES[2:]
    valid = all(
        enough(s)
        and pairs[s]["ratio"]["estimate"] is not None
        and pairs[s]["ratio"]["defined"] >= 0.95 * REPLICATES
        for s in primary
    )
    gain = all(practical(s) for s in primary) if valid else None
    added = (
        all(pairs[s]["difference"]["ci975"][0] > 0 for s in cheap)
        if all(enough(s) for s in cheap)
        else None
    )
    return dict(enriched=gain, over_both_heuristics=added, positive_days=int(positive_days))


def report_taxa(slots, parent, dates, marks, inside, picks, prob):
    require(
        len(slots) == len(parent) == len(dates) == len(prob) == len(marks)
        and inside.shape == marks.shape,
        "alignment",
    )
    days, day = np.unique(dates, return_inverse=True)
    day = day.reshape(-1)
    methods = {"pool": np.ones(len(slots), bool), **picks}
    n = int(picks["ranked300"].sum())
    selected = np.bincount(day[picks["ranked300"]], minlength=len(days))
    for k, v in picks.items():
        require(
            v.dtype == bool
            and int(v.sum()) == n
            and np.array_equal(np.bincount(day[v], minlength=len(days)), selected),
            k,
        )
    require(
        np.allclose(
            np.bincount(day, weights=prob, minlength=len(days)), selected, atol=1e-8, rtol=0
        ),
        "expected counts",
    )
    names = ["ranked300", *REFERENCES]
    table = {}
    contrasts = {}
    daily = []
    for col, key in enumerate(TAXA):
        y = marks[:, col] / RATE
        total = float(y.sum())
        counts = {}
        sums = {}
        for s, which in methods.items():
            valid = which & (y > 0)
            exposure = float(y[which].sum())
            bydate = np.bincount(day[which], weights=y[which], minlength=len(days))
            sums[s] = bydate
            counts[s] = dict(
                seconds=exposure,
                denominator=float(which.sum()) * SIZE / RATE,
                fraction=exposure / (which.sum() * SIZE / RATE),
                coverage=exposure / total if total else None,
                hits=int(valid.sum()),
                full=int(inside[which, col].sum()),
                parents=len(np.unique(parent[valid])),
                days=int((bydate > 0).sum()),
                peak_day_share=float(bydate.max() / exposure) if exposure else None,
            )
        sums["expected"] = np.bincount(day, weights=prob * y, minlength=len(days))
        expected = float(sums["expected"].sum())
        counts["expected"] = dict(
            seconds=expected,
            denominator=n * SIZE / RATE,
            fraction=expected / (n * SIZE / RATE),
            coverage=expected / total if total else None,
            hits=float(prob[y > 0].sum()),
            full=float(prob[inside[:, col]].sum()),
        )
        table[key] = counts
        if key in ("cetacean", "non_orca", "orca", "sea lion", "all_animals"):
            mat = np.column_stack([selected * SIZE / RATE] + [sums[s] for s in names])
            contrasts[key] = evaluate_dates(mat, names)
            for j, t in enumerate(days):
                daily.append(
                    dict(
                        day=str(t),
                        category=key,
                        selected=float(mat[j, 0]),
                        **{s: float(arr[j]) for s, arr in sums.items()},
                    )
                )
    verdict = decision(contrasts["cetacean"], table["cetacean"]["pool"]["days"])
    return dict(
        taxa=table, paired=contrasts, decision=verdict, days=len(days), selected_windows=n
    ), daily


def discrimination(y, z):
    from sklearn.metrics import average_precision_score, roc_auc_score

    require(len(y) == len(z) > 0 and set(y) == {0, 1} and np.isfinite(z).all(), "binary task")
    # Stable provider order resolves ties within a role.
    top = np.argsort(-z, kind="stable")[: (len(z) + 2) // 3]
    return dict(
        n=len(y),
        positive=int(y.sum()),
        prevalence=float(y.mean()),
        ap=float(average_precision_score(y, z)),
        auc=float(roc_auc_score(y, z)),
        top_n=len(top),
        top_positive=int(y[top].sum()),
        top_share=float(y[top].mean()),
    )
