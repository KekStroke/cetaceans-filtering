"""Frozen single-token timing. Fits receive annotations on source-train only.

The scoring step opens the target labels after writing predictions for every
geometrically admissible cell. Unknown background blocks donor experiments.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .cells import truth
from .io import read, rows, log, save, sha256, write_rows
from .uncertainty import draws, finite, interval, ratio

TAGS = ["D0"] + [f"W{i}" for i in range(10)]
LAYERS = ["quarter", "middle", "three_quarter", "last"]


def physical(cell):
    return cell["id"], cell["start"], cell["end"]


def layout(folder):
    info = read(folder/"timing.json")
    if sha256(folder/"cells.jsonl") != info["files"]["cells.jsonl"]:
        raise ValueError("coordinate checksum")
    cells = list(rows(folder/"cells.jsonl"))
    keys = {physical(c) for c in cells}
    if len(keys) != len(cells) or len(keys) != info["cells"]:
        raise ValueError("repeated or missing cell")
    return info, cells


def train_record(r, tag):
    if tag[0] != r["archive"]:
        return False
    if tag[0] == "D":
        return r["role"] == "train"
    return r["strict"] and r["roles"][int(tag[1:])] == "train"


def target_record(r, source):
    if source == "D":
        return r["archive"] == "W" and r["strict"]
    return r["archive"] == "D" and r["role"] == "test"


def linear_probe(x, train, y):
    """Predict in chunks, using the source statistics even on out-of-domain rows."""
    if not np.array_equal(np.unique(y), np.arange(4)):
        return np.full(len(x), -1, np.int8), None
    scale = StandardScaler()
    z = scale.fit_transform(np.asarray(x[train], dtype=np.float64))
    clf = LogisticRegression(multi_class="multinomial", class_weight="balanced", C=1.,
                             max_iter=3000, tol=1e-4, solver="lbfgs", penalty="l2")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(z, y)
    if not np.array_equal(clf.classes_, np.arange(4)):
        raise ValueError("missing class")
    output = np.empty(len(x), np.int8)
    for start in range(0, len(x), 4096):
        batch = np.asarray(x[start:start+4096], dtype=np.float64)
        scores = clf.decision_function(scale.transform(batch))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite timing scores")
        output[start:start+len(batch)] = scores.argmax(1)
    return output, dict(mean=scale.mean_, scale=scale.scale_, coef=clf.coef_,
                        bias=clf.intercept_, steps=clf.n_iter_)


def fit(folder, records, out, compare):
    info, original = layout(folder)
    subset = {physical(c) for c in original}
    for other in compare:
        subset.intersection_update(physical(c) for c in layout(other)[1])
    idx = [i for i, r in enumerate(original) if physical(r) in subset]
    idx.sort(key=lambda i: physical(original[i]))
    cells = [original[i] for i in idx]
    by_file = defaultdict(list)
    for i, r in enumerate(cells):
        by_file[r["id"]].append(i)
    if not by_file or any(k not in records for k in by_file):
        raise ValueError("unexpected timing IDs")
    out.mkdir(exist_ok=True, parents=True)
    digest = write_rows(out/"paired.jsonl",
                        (dict(id=c["id"], start=c["start"], end=c["end"]) for c in cells))
    offsets = np.unique([c["delta"] for c in cells], return_counts=True)
    measures = LAYERS + (["input"] if "input.npy" in info["files"] else [])
    predictions = np.full((len(TAGS), len(measures), len(cells)), -1, np.int8)
    proof = dict(model=info["model"], cohort=digest, offsets=list(map(lambda a: a.tolist(), offsets)),
                 paired=len(cells), original=len(original), axis=info["axis"], probes=measures,
                 reference=[sha256(p/"timing.json") for p in compare],
                 timing=sha256(folder/"timing.json"), source={}, fitted={})
    training = []
    for tag in TAGS:
        mask = np.full(len(cells), -1, np.int8)
        for k, indices in by_file.items():
            if train_record(records[k], tag):
                mask[indices] = truth([cells[j] for j in indices], records[k]["toa_ns"])[0]
        train = np.flatnonzero(mask >= 0)
        target = mask[train]
        proof["source"][tag] = dict(n=len(train), support=np.bincount(target, minlength=4).tolist())
        training.append((train, target))
    last = time.monotonic()
    for fn in ("tokens.npy", "input.npy"):
        if fn not in info["files"]:
            continue
        if sha256(folder/fn) != info["files"][fn]:
            raise ValueError("changed timing features")
        array = np.load(folder/fn, mmap_mode="r")
        if len(original) != len(array):
            raise ValueError("timing array length")
        for depth in (range(4) if fn == "tokens.npy" else [4]):
            features = array[idx, depth] if depth < 4 else array[idx]
            for t, (train, y) in enumerate(training):
                pred, params = linear_probe(features, train, y)
                predictions[t, depth] = pred
                name = f"{TAGS[t]}-{measures[depth]}.npz"
                if params is not None:
                    np.savez(out/name, **params)
                    proof["fitted"][name] = sha256(out/name)
                if time.monotonic()-last >= 54:
                    log("fitting", model=info["model"], depth=depth, tag=TAGS[t], n=len(train))
                    last = time.monotonic()
            del features
    np.save(out/"predictions.npy", predictions)
    proof["predictions"] = sha256(out/"predictions.npy")
    save(out/"frozen.json", proof)
    log("timing_fitted", model=info["model"], cells=len(cells), fits=len(proof["fitted"]))


def bootstrap_ba(y, pred, group):
    levels, count = draws(group)
    present = np.array([group == g for g in levels], dtype=np.int32)
    total = np.stack([present[:, y == k].sum(1) for k in range(4)], axis=-1)
    tp = np.stack([present @ ((y == k) & (pred == k)).T for k in range(4)], axis=-1)
    w = np.vstack((np.ones((1, len(levels))), count))
    totals = w @ total
    tp = (w @ tp.reshape(len(levels), -1)).reshape(len(w), len(pred), 4)
    ba = ratio(tp, totals[:, None]).mean(-1)
    ba[:, np.any(pred < 0, axis=1)] = np.nan
    return ba[0], ba[1:]


def permute_ba(y, pred, wav, repetitions=1000):
    """Permute targets inside each WAV in stable time order, sharing permutations across fits."""
    groups = [np.flatnonzero(wav == k) for k in np.unique(wav)]
    support = np.bincount(y, minlength=4)
    result = np.full((repetitions, len(pred)), np.nan)
    if np.all(support):
        for i in range(repetitions):
            rng = np.random.Generator(np.random.PCG64(2027+i))
            p = y.copy()
            for idx in groups:
                p[idx] = rng.permutation(y[idx])
            result[i] = ((pred == p) @ (0.25/support[p]))
    result[:, np.any(pred < 0, axis=1)] = np.nan
    return result

def summarize(proof, pred, labels, groups, out, source):
    mask = groups[source]["rows"]
    y = labels[mask]
    rotation = [0] if source == "D" else list(range(1, 11))
    n = len(rotation)
    m = len(proof["probes"])
    z = pred[rotation][:, :, mask].reshape(n*m, len(mask))
    wav, group = groups[source]["wav"], groups[source]["group"]
    if not len(y):
        raise ValueError("no single-TOA cells")
    point, boots = bootstrap_ba(y, z, group)
    null = permute_ba(y, z, wav)
    result = []
    data = dict()
    for name, values in (("estimate", point[None]), ("bootstrap", boots), ("null", null)):
        q = values.reshape(-1, n, m)
        q = np.concatenate((q, q[:, :, 1:2]-q[:, :, 3:4]), axis=2)
        data[name] = q
    probes = proof["probes"] + ["middle_minus_last"]
    np.savez(out/(source+"_resampling.npz"), **data)
    for col, probe in enumerate(probes):
        for r in list(range(n)) + [None]:
            estimate, boot, perm = [
                v[:, r, col] if r is not None else v[:, :, col].mean(1)
                for v in data.values()
            ]
            point = estimate[0]
            values = data["estimate"][0, :, col]
            if r is not None:
                values = values[r:r+1]
            valid = values[np.isfinite(values)]
            # Conditional label permutations are shared by all layers and rotations.
            tail = ((1+np.sum(perm >= point-1e-12))/(len(perm)+1)
                    if np.isfinite(point) and np.isfinite(perm).all() else None)
            result.append(dict(model=proof["model"], source=source, rotation=r, probe=probe,
                               cells=len(y), files=len(set(wav)), groups=len(set(group)),
                               support=np.bincount(y, minlength=4).tolist(), estimate=finite(point),
                               rotations=len(values), defined_rotations=len(valid),
                               conditional_mean=float(valid.mean()) if len(valid) else None,
                               p_greater=tail, permutation_mean=finite(perm.mean()), **interval(boot)))
    return result


def evaluate(folder, roles, out):
    proof = read(out/"frozen.json")
    if sha256(out/"predictions.npy") != proof["predictions"] or sha256(out/"paired.jsonl") != proof["cohort"]:
        raise ValueError("timing records changed")
    info = read(folder/"timing.json")
    pred = np.load(out/"predictions.npy")
    cells = list(rows(out/"paired.jsonl"))
    by_file = defaultdict(list)
    for i, row in enumerate(cells):
        by_file[row["id"]].append(i)
    records = {r["id"]: r for r in rows(roles/"clicks.jsonl")}
    groups = {s: dict(rows=[], wav=[], group=[]) for s in ("D", "W")}
    labels = np.full(len(cells), -1, np.int8)
    coverage = []
    for k in sorted(info["by_file"]):
        r = records[k]
        ix = np.asarray(by_file[k], dtype=np.int64)
        q, meta = truth([cells[i] for i in ix], r["toa_ns"])
        if r["full_coverage_verified"]:
            raise ValueError("re-audit context eligibility for full coverage")
        labels[ix] = q
        rec = info["by_file"][k]
        # No documented continuous background or exhaustive region in any of these WAVs.
        coverage.append(dict(meta, **rec, id=k, unpaired=rec["kept"]-len(ix), paired=len(ix),
                             unknown_background=meta["n1"], continuous_donor=0, composite_donor=0))
        for source in ("D", "W"):
            if target_record(r, source):
                selected = ix[q >= 0]
                g = groups[source]
                g["rows"].extend(selected)
                g["group"].extend([r.get("joint", r["group"])]*len(selected))
                g["wav"].extend([k]*len(selected))
    scores = []
    for source in groups:
        groups[source] = {k: np.asarray(v) for k, v in groups[source].items()}
        scores.extend(summarize(proof, pred, labels, groups, out, source))
    save(out/"measured.json", dict(model=proof["model"], cohort=proof["cohort"], frozen=sha256(out/"frozen.json"),
                                   coverage=write_rows(out/"coverage.jsonl", coverage),
                                   scores=write_rows(out/"scores.jsonl", scores),
                                   labels=sha256(roles/"clicks.jsonl"),
                                   caveat="one known TOA per cell; unobserved clicks possible"))
    log("timing_complete", model=proof["model"], observed=int((labels >= 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roles", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--match", nargs="*", type=Path, default=[])
    args = ap.parse_args()
    if sha256(args.roles/"clicks.jsonl") != read(args.roles/"roles.json")["clicks"]:
        raise ValueError("changed cohort")
    records = {r["id"]: {k: v for k, v in r.items() if k in ("archive", "role", "roles", "strict")
                         or (k == "toa_ns" and any(train_record(r, t) for t in TAGS))}
               for r in rows(args.roles/"clicks.jsonl")}
    log("timing_begin", models=1+len(args.match))
    fit(args.folder, records, args.out, args.match)
    evaluate(args.folder, args.roles, args.out)


if __name__ == "__main__":
    main()
