"""Coverage of known positive intervals at fixed retention budgets.

The inputs are frozen train scores. Equal scores share inclusion mass. No
sampler, network, selection threshold or validation set is updated here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mmb.io import log, read, save, sha256

FRACTIONS = (1, 2, 5, 10, 20, 25, 50, 75, 100)


def budgets(x, fractions=FRACTIONS):
    """Return expected inclusion weights. Do not break ties by label or time."""
    p = np.array(fractions, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("invalid scores")
    if p.ndim != 1 or not p.size or not ((p > 0) & (p <= 100)).all():
        raise ValueError("invalid budgets")
    _, inv, counts = np.unique(-x, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    capacity = (p * x.size / 100)[:, None]
    return np.clip((capacity - start[None, :]) / counts[None, :], 0, 1)[:, inv.reshape(-1)]


def by_group(x, groups):
    if len(x) != len(groups):
        raise ValueError("unaligned groups")
    weights = np.empty((len(FRACTIONS), len(x)), float)
    for idx in groups_of(groups):
        weights[:, idx] = budgets(x[idx])
    return weights


def groups_of(g):
    order = np.argsort(g, kind="stable")
    return np.split(order, 1 + np.flatnonzero(np.diff(g[order])))


def tally(values, group):
    return np.stack([np.bincount(group, weights=v) for v in values])


def evidence(z, group, scores, reps=10000):
    labels = z["any"]
    if not all(
        v.shape == group.shape
        and np.isfinite(v).all()
        and (v >= 0).all()
        and (v <= 1 + 1e-9).all()
        and v.sum() > 0
        for v in z.values()
    ):
        raise ValueError("invalid annotations")
    groups, n = np.unique(group, return_counts=True)
    if not np.array_equal(groups, np.arange(len(groups))):
        raise ValueError("invalid groups")
    seconds = np.bincount(group, weights=labels) * 2.5
    # Reuse the same paired group samples at every budget and for all scores.
    rng = np.random.Generator(np.random.PCG64(2027))
    draws = np.empty((reps, len(n)), float)
    for row in draws:
        row[:] = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n))
    mass = draws @ seconds
    counts = draws @ n
    valid = mass > 0
    if not valid.any():
        raise ValueError("no defined replicates")

    def ci(a):
        return np.quantile(a[valid], [0.025, 0.975]).tolist()

    result = dict(
        groups=len(n),
        marked_groups=int((seconds > 0).sum()),
        windows=len(group),
        seconds=float(seconds.sum()),
        taxa={
            key: dict(
                groups=int(len(np.unique(group[v > 0]))),
                seconds=float(v.sum() * 2.5),
                windows=int((v > 0).sum()),
            )
            for key, v in z.items()
        },
        valid=int(valid.sum()),
        replicates=reps,
        seed=2027,
        records=[],
    )
    for mode in ("within", "global"):
        fits = {}
        for name, s in scores.items():
            if s.shape != group.shape:
                raise ValueError("unaligned scores")
            w = by_group(s, group) if mode == "within" else budgets(s)
            denom = tally(w, group)
            hits = tally(w * labels, group) * 2.5
            np.testing.assert_allclose(w.sum(1), np.array(FRACTIONS) * len(group) / 100)
            if mode == "within":
                np.testing.assert_allclose(denom, np.array(FRACTIONS)[:, None] * n[None, :] / 100)
            p = denom.sum(1)
            coverage = hits.sum(1) / seconds.sum()
            kept = (draws @ denom.T) / counts[:, None]
            resampled = (draws @ hits.T) / np.where(valid, mass, 1)[:, None]
            fits[name] = (coverage, resampled)
            tax = {k: (w @ v / v.sum()) for k, v in z.items()}
            hit = w @ (labels > 0)
            for j, f in enumerate(FRACTIONS):
                r = dict(
                    method=name,
                    mode=mode,
                    budget=f,
                    expected_windows=float(p[j]),
                    coverage=float(coverage[j]),
                    ci=ci(resampled[:, j]),
                    delta=float(coverage[j] - f / 100),
                    delta_ci=ci(resampled[:, j] - kept[:, j]),
                    hit_fraction=float(hit[j] / p[j]),
                    hit_coverage=float(hit[j] / (labels > 0).sum()),
                    marked_fraction=float(hits[j].sum() / (2.5 * p[j])),
                    support=int((denom[j] > 0).sum()),
                    effective_groups=float(p[j] ** 2 / (denom[j] ** 2).sum()),
                    taxa={k: float(a[j]) for k, a in tax.items()},
                )
                if name == "activity":
                    base, per = fits["energy"]
                    r.update(
                        activity_minus_energy=float(coverage[j] - base[j]),
                        paired_ci=ci(resampled[:, j] - per[:, j]),
                    )
                result["records"].append(r)
    return result


def load(activity, exposure, indicator):
    from .activity import normalize

    stats = read(activity / "verified.json")
    ext = read(indicator / "indicator.json")
    receipt = read(exposure / "human.json")
    paths = {
        "marks": exposure / "marks.npz",
        "external": indicator / "scores.npy",
        **{k: activity / (k + ".npz") for k in ("energy", "sample", "stats")},
    }
    hashes = {k: sha256(path) for k, path in paths.items()}
    if hashes["external"] != ext["sha256"] or any(
        hashes[k] != stats[k] for k in ("energy", "sample", "stats")
    ):
        raise ValueError("changed model scores")
    if read(indicator / "stream.json")["source"] != stats["windows_sha"]:
        raise ValueError("mismatched window order")
    with np.load(paths["marks"], allow_pickle=False) as archive:
        ids = archive["ids"]
        group = archive["groups"].reshape(-1)
        z = {k: archive[k] for k in archive.files if k not in ("ids", "groups")}
    if (
        len(ids) != 82080
        or len(np.unique(ids)) != len(ids)
        or not (np.diff(ids) > 0).all()
        or ids.min() < 0
        or ids.max() >= 410400
        or len(np.unique(group)) != 494
        or (z["any"] > 0).sum() != 2819
        or set(z) != set(receipt["results"])
    ):
        raise ValueError("invalid human annotation subset")
    for k, v in z.items():
        np.testing.assert_allclose(v.sum() * 2.5, receipt["results"][k]["A"]["marked_seconds"])
    with np.load(paths["stats"], allow_pickle=False) as f:
        s = f["scores"][ids]
        m = f["metrics"][ids]
    y = np.load(paths["external"], allow_pickle=False, mmap_mode="r")
    if y.shape != (420000, 12):
        raise ValueError("external score coverage")
    raw = y[9600 + ids].max(axis=1)
    e = np.empty_like(s)
    for role, arr in (("energy", e), ("sample", s)):
        with np.load(paths[role], allow_pickle=False) as f:
            pool = f["active"][ids]
        for idx in groups_of(group):
            norm = normalize(m[idx, :5])
            values = (
                norm[:, 0] if role == "energy" else norm @ np.array([0.1, 0.1, 0.3, 0.25, 0.25])
            )
            values[m[idx, -1] > 0] = -5
            if role == "energy":
                e[idx] = values
            np.testing.assert_allclose(arr[idx], values, atol=1e-6)
            top = np.argsort(-arr[idx], kind="stable")[: (len(idx) + 3) // 4]
            if not np.array_equal(np.sort(top), np.flatnonzero(pool[idx])):
                raise ValueError("changed original selection")
    return z, group, dict(energy=e, activity=s, indicator=raw), hashes


def components(z):
    """Decompose the observed seconds only if marked intervals are additive."""
    taxa = [k for k in z if k != "any"]
    if not np.allclose(np.sum([z[k] for k in taxa], axis=0), z["any"], rtol=0, atol=1e-8):
        raise ValueError("overlapping taxon annotations")
    return {
        "any": z["any"],
        **{k: z[k] for k in taxa},
        **{"without " + k: z["any"] - z[k] for k in taxa},
    }


def breakdown(activity, exposure, z, g, s):
    """Post hoc sensitivity. Keep every acoustic observation in the denominator."""
    labels = components(z)
    with np.load(exposure / "marks.npz", allow_pickle=False) as f:
        idx = f["ids"]
    order = exposure / "order.npz"
    if sha256(order) != read(exposure / "exposure.json")["order"]:
        raise ValueError("exposure order")
    with np.load(order, allow_pickle=False) as f:
        slots = f["seed17"].reshape(-1)
    if slots.shape != (1600000,) or slots.min() != 0 or slots.max() != 410399:
        raise ValueError("invalid schedule")
    template = read(exposure / "human.json")["results"]
    cols = ["A", "energy", "sample"]
    mass = np.stack(list(labels.values()))
    n = np.bincount(g)
    rng = np.random.Generator(np.random.PCG64(2027))
    draws = np.empty((10000, len(n)), float)
    for row in draws:
        row[:] = np.bincount(rng.integers(len(n), size=len(n)), minlength=len(n))
    counts = {}
    for key in cols:
        if key == "A":
            m = np.arange(410400)
        else:
            with np.load(activity / (key + ".npz"), allow_pickle=False) as f:
                m = f["mapping"]
        counts[key] = dict(
            one=np.bincount(m, minlength=len(m))[idx],
            actual=np.bincount(m[slots], minlength=len(m))[idx],
            quarter=np.full(len(g), 0.25)
            if key == "A"
            else by_group(s["activity" if key == "sample" else "energy"], g)[FRACTIONS.index(25)],
        )
    ref = tally(mass, g)
    results = []
    for run in ("one", "actual", "quarter"):
        ratios = {}
        reps = {}
        supports = {}
        for key in cols:
            w = counts[key][run]
            per_group = np.bincount(g, weights=w)
            np.testing.assert_allclose(per_group, np.bincount(g, weights=counts["A"][run]))
            parts = tally(mass * w, g)
            den = ref if run == "quarter" else np.repeat(per_group[None, :], len(labels), axis=0)
            boot_den = draws @ den.T
            supports[key] = float(w.sum())
            ratios[key] = parts.sum(1) / den.sum(1)
            reps[key] = (draws @ parts.T) / np.where(boot_den > 0, boot_den, np.nan)
            if run != "quarter":
                name = "fraction_20k" if run == "actual" else "fraction"
                for j, k in enumerate(labels):
                    if k in template:
                        np.testing.assert_allclose(ratios[key][j], template[k][key][name])
        for j, taxon in enumerate(labels):
            rec = dict(
                run=run,
                taxon=taxon,
                expected_positions=supports["A"],
                reference_seconds=float(2.5 * ref[j].sum()),
                values={k: float(r[j]) for k, r in ratios.items()},
                contrasts={},
            )
            for a, b in (("sample", "A"), ("energy", "A"), ("sample", "energy")):
                delta = reps[a][:, j] - reps[b][:, j]
                valid = np.isfinite(delta)
                if not valid.any():
                    raise ValueError("no valid pairs")
                rec["contrasts"][a + "-" + b] = dict(
                    delta=float(ratios[a][j] - ratios[b][j]),
                    ci=np.quantile(delta[valid], [0.025, 0.975]).tolist(),
                    valid=int(valid.sum()),
                )
            results.append(rec)
    return dict(posthoc=True, additive=True, seed=17, order_sha=sha256(order), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("activity", "exposure", "indicator", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    log("selection_curve_inputs", budgets=FRACTIONS, replicates=10000)
    z, g, s, hashes = load(args.activity, args.exposure, args.indicator)
    result = evidence(z, g, s)
    result["sensitivity"] = breakdown(args.activity, args.exposure, z, g, s)
    result.update(inputs=hashes, train_only=True)
    save(args.out / "coverage.json", result)
    log("curves_complete", valid=result["valid"], rows=len(result["records"]), errors=0)


if __name__ == "__main__":
    main()
