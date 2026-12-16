"""Sampling audit. A slot refers to the common ordered multiset before either draw."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np

from mmb.io import log, save, sha256, write_rows

from .filter_roles import ARMS, TARGET, TRAIN, require


def hashes(samples):
    """An identical 16 kHz mono signed int16 stream has one identity."""
    x = np.asarray(samples)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("nonfinite PCM")
    q = np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")
    code = np.asarray([hashlib.sha256(w).digest() for w in q], dtype="V32")
    return code, (np.ptp(q.astype(np.int32), axis=1) > 0)


def clean(groups, labels, digests, ok):
    require(len(labels) == len(groups) <= len(digests) == len(ok), "bad identity table")
    _, keys, n = np.unique(digests, return_inverse=True, return_counts=True)
    dup = n[keys.reshape(-1)[: len(labels)]] > 1
    bad = dup | (~ok[: len(labels)])
    out_group = groups.copy()
    out_label = labels.copy()
    out_group[bad] = -1
    out_label[bad] = 0
    require(not np.any((out_group >= 0) & (out_label > 0)), "split leakage")
    return (
        out_group,
        out_label,
        dict(
            repeated_candidates=int((dup & (groups >= 0)).sum()),
            repeated_filter=int((dup & (labels > 0)).sum()),
            repeated_signatures=int((n > 1).sum()),
            constant=int((~ok).sum()),
            quarantined=int(bad.sum()),
        ),
    )


def quota(counts, budget):
    total = sum(counts.values())
    require(0 < budget <= total and all(n > 0 for n in counts.values()), "draw exceeds pool")
    k = {s: budget * n // total for s, n in counts.items()}
    keys = sorted(counts, key=lambda s: (-(budget * counts[s] % total), s))
    for s in keys[: budget - sum(k.values())]:
        k[s] += 1
    require(sum(k.values()) == budget and all(k[s] <= counts[s] for s in k), "integer quotas")
    return k


def partition(groups, indices):
    ix = indices[np.argsort(groups[indices], kind="stable")]
    a, b = np.unique(groups[ix], return_index=True)
    return {int(k): v for k, v in zip(a, np.split(ix, b[1:]))}


def choose(groups, names, score, budget=TARGET):
    pool = np.flatnonzero(groups >= 0)
    require(len(set(names)) == len(names) and np.isfinite(score[pool]).all(), "score coverage")
    chunks = partition(groups, pool)
    goals = quota({names[k]: len(t) for k, t in chunks.items()}, budget)
    uniform = np.random.Generator(np.random.PCG64(2027))
    tie = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2027, 1])))
    arms = {key: [] for key in ARMS}
    rows = []
    for g in sorted(chunks, key=lambda k: names[k]):
        x = chunks[g]
        count = goals[names[g]]
        pick = uniform.permutation(x)[:count]
        ix = tie.permutation(x)
        top = ix[np.argsort(-score[ix], kind="stable")][:count]
        threshold = score[top[-1]] if count else None
        arms[ARMS[0]].append(np.sort(pick))
        arms[ARMS[1]].append(np.sort(top))
        rows.append(
            dict(
                group=g,
                stratum=names[g],
                n=len(x),
                k=count,
                fraction=count / len(x),
                minimum=float(score[x].min()),
                median=float(np.median(score[x])),
                maximum=float(score[x].max()),
                cutoff=float(threshold) if count else None,
                tied=int((score[x] == threshold).sum()) if count else 0,
            )
        )
    arms = {k: np.concatenate(ids) for k, ids in arms.items()}
    require(np.array_equal(groups[arms[ARMS[0]]], groups[arms[ARMS[1]]]), "unmatched strata")
    for v in arms.values():
        require(len(v) == len(np.unique(v)) == budget and (groups[v] >= 0).all(), "invalid draw")
    return arms, rows


def describe(slot, pid, start, roster):
    p = pid[slot]
    t = start[slot]
    order = np.lexsort((t, p))
    neighbors = (np.diff(p[order]) == 0) & (np.diff(t[order]) == 40000)
    parents, counts = np.unique(p, return_counts=True)
    sources = Counter()
    days = set()
    stations = set()
    for i, n in zip(parents, counts):
        r = roster[i]
        sources[r["version"] + "/" + r["family"]] += int(n)
        days.add(r["day"])
        stations.add(r["group"])
    ans = dict(
        windows=dict(sources),
        parents=len(parents),
        days=len(days),
        groups=len(stations),
        neighbors=int(neighbors.sum()),
        hours=len(slot) / 1440,
        indices=hashlib.sha256(slot.astype("<i8")).hexdigest(),
    )
    return ans


def commit(out, index, roster, group_names, groups, digest, values, quality, claims):
    out.mkdir(parents=True, exist_ok=False)
    arms, limits = choose(groups, group_names, values)
    seen = {}
    for k, v in arms.items():
        require(
            len(np.unique(digest[v])) == TARGET and np.all(np.isfinite(values[v])), "nonunique PCM"
        )
        seen[k] = describe(v, index["parent"], index["frame"], roster)
        require(
            int((v >= TRAIN).sum()) > 0 and not (index["label"][v] > 0).any(), "label intersection"
        )
    require(seen[ARMS[0]]["windows"] == seen[ARMS[1]]["windows"], "source mix")
    shared = int(len(np.intersect1d(*arms.values())))
    np.savez_compressed(
        out / "slots.npz", **{k: v.astype("<i4") for k, v in arms.items()}, eligible=(groups >= 0)
    )
    pool = np.flatnonzero(groups >= 0)
    np.save(out / "scores.npy", values[pool], allow_pickle=False)
    np.save(out / "identities.npy", digest, allow_pickle=False)
    result = dict(
        arms=seen,
        overlap=shared,
        quarantine=quality,
        candidates=len(pool),
        hours=len(pool) / 1440,
        inventory=claims,
        groups=write_rows(out / "quotas.jsonl", limits),
        slots=sha256(out / "slots.npz"),
        scores=sha256(out / "scores.npy"),
        identities=sha256(out / "identities.npy"),
    )
    save(out / "locked.json", result)
    log(
        "draw_locked",
        hours=300,
        arms=ARMS,
        overlap=shared,
        sha256=sha256(out / "locked.json"),
        errors=0,
    )
    return arms, result
