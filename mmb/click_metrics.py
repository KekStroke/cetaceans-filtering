"""Grouped click evaluation with an explicit known-point interpretation.

The score files include a sensitivity analysis assuming entire recordings are
observable. The primary release fields for F1 and AP stay null for point data.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from .events import TOLERANCES, logit_threshold, match_detail, peaks, tp_increments
from .grids import file_grid
from .io import log, read, reserve, rows, save, sha256, write_rows

MAIN = 20_000_000
SEEDS = (5, 11, 23)


def suppress(t, score, cand, r):
    """Parallel independent maxima in a radius graph, equivalent to sorted greedy NMS.

    Multiple peaks can win at once if each outranks all its surviving neighbours.
    Revisit candidates beyond a removed peak until every component is resolved.
    """
    if not r or len(cand) < 2 or (np.diff(t[cand]) > r).all():
        return cand
    active, output = cand, []
    while len(active):
        u = t[active]
        z = score[active]
        winner = np.ones(len(u), bool)
        for d in range(1, len(u)):
            near = u[d:]-u[:-d] <= r
            if not near.any():
                break
            earlier = z[:-d] >= z[d:]
            winner[d:] &= ~(near & earlier)
            winner[:-d] &= ~(near & ~earlier)
        if not winner.any():
            raise ValueError("no peak winner")
        output.append(active[winner])
        if winner.all():
            break
        keep = u[winner]
        active = active[np.searchsorted(keep, u+r, "right") == np.searchsorted(keep, u-r)]
    return np.sort(np.concatenate(output))


def frac(x, y):
    return float(x/y) if y else None


def summarize(c):
    tp, fp, fn, dup = map(int, c)
    return dict(tp=tp, fp=fp, fn=fn, duplicates=dup,
                precision=frac(tp, tp+fp), recall=frac(tp, tp+fn), f1=frac(2*tp, 2*tp+fp+fn),
                dup_fp=frac(dup, fp), dup_all=frac(dup, tp+fp))


def combine(items):
    """Aggregate one split/seed/rotation, or all held-out years for Watkins."""
    pred = np.array([x["count"] for x in items], dtype=np.int64)
    out = summarize(pred.sum(0)) if all(x["threshold"] is not None for x in items) else None
    scores = np.concatenate([x["scores"] for x in items])
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    true_n = sum(x["n"] for x in items)
    ap = None
    if true_n:
        ap = 0.
        if len(scores):
            endings = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
            tp = np.cumsum(np.concatenate([x["increment"] for x in items])[order], dtype=np.int64)[endings]
            ap = float(np.sum(np.diff(tp, prepend=0) * (tp/(endings+1))) / true_n)
    return dict(files=len(items), annotations=true_n, candidates=len(scores), counts=out,
                known_point_recall=out["recall"] if out else None, sensitivity_ap=ap,
                primary_f1=None, primary_ap=None)


@lru_cache(maxsize=256)
def grid(duration, axis, native):
    return file_grid(duration, axis, native)[0]


def evaluate_file(r, axis, lock, logits):
    native = lock["native"]
    t = grid(r["duration_ns"], axis, native)
    if len(t) != len(logits):
        raise ValueError("node grid length changed")
    night = r.get("role") == "night"
    local = peaks(t, logits, 0)
    variants = {}
    kept = {}
    if not night:
        kept["local"] = local.astype(np.int32)
    for mode, radius in (("main", lock["radius"]), ("zero", 0)):
        if mode == "zero" and not lock["radius"]:
            variants[mode] = variants["main"]
            continue
        point = lock["tuning"][str(radius)]["f1"]
        threshold = point["threshold"] if point is not None else None
        cutoff = logit_threshold(threshold) if threshold else np.inf
        # Lower peaks cannot suppress a decision above a fixed threshold.
        if night:
            chosen = suppress(t, logits, local[logits[local].astype(np.float64) >= cutoff], radius)
            kept[mode] = chosen.astype(np.int32)
            variants[mode] = dict(threshold=threshold, alarms=len(chosen) if point is not None else None)
            continue
        cand = suppress(t, logits, local, radius)
        if mode == "main" and radius:
            kept["main"] = cand.astype(np.int32)
        u, z = t[cand], logits[cand]
        decisions = u[z.astype(np.float64) >= cutoff]
        truth = r["toa_ns"]
        variants[mode] = {}
        for tol in TOLERANCES if r.get("strict", True) else (MAIN,):
            counts = match_detail(decisions, truth, tol).tolist()
            variants[mode][tol] = dict(count=counts, threshold=threshold, scores=z,
                increment=tp_increments(u, z, truth, tol), n=len(truth))
    return variants, kept

def partitions(items):
    """W38 is used at 20 ms only. W37 is an additional constant-cohort profile."""
    w = items[0][0]["archive"] == "W"
    for mode in ("main", "zero"):
        for tol in TOLERANCES:
            if w and tol == MAIN:
                yield mode, "W38", tol, combine([v[mode][tol] for _, v in items])
            kept = [v[mode][tol] for r, v in items if r.get("strict", True)]
            if kept:
                yield mode, "W37" if w else "D8", tol, combine(kept)


def role_tables(items, fields):
    if len(set(r["id"] for r, _ in items)) != len(items):
        raise ValueError("reused test WAV within one seed")
    n = len(items)
    if n != (8 if items[0][0]["archive"] == "D" else 38):
        raise ValueError("held-out coverage")
    for mode, group, tol, scores in partitions(items):
        if scores["annotations"] != {"D8": 5766, "W38": 1738, "W37": 1660}[group]:
            raise ValueError("wrong click denominator")
        yield dict(fields, nms=mode, cohort=group, tol=tol, **scores)


def night_table(items, fields):
    if len(items) != 43:
        raise ValueError("night cohort")
    hours = sum(r["duration_ns"] for r, _ in items)/3.6e12
    for mode in ("main", "zero"):
        counts = [v[mode]["alarms"] for _, v in items]
        total = sum(counts) if None not in counts else None
        yield dict(fields, nms=mode, files=43, hours=hours, alarms=total,
                   threshold=items[0][1][mode]["threshold"], exposure="one_provider_noise_night",
                   far_per_hour=total/hours if total is not None else None,
                   poisson95_if_zero=float(-np.log(.05)/hours) if total == 0 else None)


def score_head(model, tag, seed, name, lock, receipt, axis, truth, pred, output):
    alignment = receipt["roles"]
    index = {k: role for role, ids in alignment.items() for k in ids}
    if len(index) != sum(map(len, alignment.values())):
        raise ValueError("overlap in detector targets")
    path = pred/"raw"/tag/str(seed)/(name+".npz")
    if sha256(path) != receipt["raw"][str(seed)][name]:
        raise ValueError("raw prediction changed")
    decisions, items, raw = [], defaultdict(list), {}
    with np.load(path, allow_pickle=False) as data:
        if set(index) != set(data.files):
            raise ValueError("prediction IDs differ")
        for k in index:
            r = truth[k]
            role = index[k]
            if r["archive"] == "W":
                want = "transfer" if tag == "D0" else r["roles"][int(tag[1:])]
            else:
                want = "transfer" if tag[0] == "W" and r["role"] == "test" else r["role"]
            if want != role:
                raise ValueError("prediction from a model that saw this file")
            variant, arrays = evaluate_file(r, axis, lock, data[k])
            items[role].append((r, variant))
            raw.update({k+"_"+n: z for n, z in arrays.items()})
            base = dict(id=k, role=role, group=r["group"], joint=r.get("joint"), year=r.get("year"),
                        strict=r.get("strict", True), duration_ns=r["duration_ns"])
            if role == "night":
                decisions.append(dict(base, night=variant))
            else:
                scores = {}
                for mode, tolerances in variant.items():
                    scores[mode] = {str(t): dict(count=x["count"] if x["threshold"] is not None else None,
                                                 threshold=x["threshold"], candidates=len(x["scores"]))
                                    for t, x in tolerances.items()}
                decisions.append(dict(base, results=scores))
    folder = output/"contributions"/tag/str(seed)/name
    folder.mkdir(exist_ok=True, parents=True)
    reserve(folder, sum(v.nbytes for v in raw.values()))
    np.savez(folder/"indices.npz", **raw)
    meta = dict(model=model, seed=seed, tag=tag, lock=lock, axis=axis, archive_scope="sensitivity_only",
                index=sha256(folder/"indices.npz"), contributions=write_rows(folder/"files.jsonl", decisions))
    save(folder/"counts.json", meta)
    return items, sha256(folder/"counts.json")


def run(roles, fitting, pred, out, *, selected_only=False):
    file = roles/"clicks.jsonl"
    if sha256(file) != read(roles/"roles.json")["clicks"]:
        raise ValueError("stale cohort")
    truth = {r["id"]: r for r in rows(file)}
    if any(r["full_coverage_verified"] for r in truth.values()):
        raise ValueError("new coverage needs an explicit interval-aware analysis")
    proof = read(pred/"infer_complete.json")
    fit = read(fitting/"fit_complete.json")
    if (fit["trained"] != proof["trained"] or proof["scope"] != "exploratory_full_file_negatives"
            or proof["model"] != fit["model"] or proof["axis"] != fit["axis"]):
        raise ValueError("prediction and fit do not match")
    model = fit["model"]
    axis = tuple(fit["axis"])
    tab, alarms, hashes = [], [], {}
    last = time.monotonic()
    log("score_begin", model=model)
    for seed in SEEDS:
        pooled = defaultdict(list)
        for tag in ["D0"]+[f"W{k}" for k in range(10)]:
            p = fitting/tag/str(seed)/"selected.json"
            if sha256(p) != fit["trained"][tag]["selection_hashes"][str(seed)]:
                raise ValueError("changed calibration")
            pick = read(p)
            if selected_only:
                expected = {grid+str(pick["selected"]) for grid in ("common","native")}
                if set(proof["outputs"][tag]["raw"][str(seed)]) != expected:
                    raise ValueError("selected-depth predictions must include both grids")
            for name, lock in pick["heads"].items():
                if selected_only and name not in expected:
                    continue
                items, h = score_head(model, tag, seed, name, lock, proof["outputs"][tag],
                                      axis, truth, pred, out)
                hashes[f"{tag}/{seed}/{name}"] = h
                for layer in ("selected", "fixed"):
                    if pick[layer] != lock["depth"] or (selected_only and layer == "fixed"):
                        continue
                    base = dict(model=model, seed=seed, layer=layer, head="native" if lock["native"] else "common",
                                source=tag[0], rotation=int(tag[1:]))
                    tab.extend(role_tables(items["transfer"], dict(base, role="transfer")))
                    if tag == "D0":
                        tab.extend(role_tables(items["test"], dict(base, role="test")))
                    else:
                        pooled[layer, base["head"]].extend(items["test"])
                    alarms.extend(night_table(items["night"], base))
                if time.monotonic()-last >= 55:
                    log("score_progress", model=model, seed=seed, tag=tag, heads=len(hashes))
                    last = time.monotonic()
        for (layer, head), items in pooled.items():
            fields = dict(model=model, seed=seed, layer=layer, head=head, source="W", rotation=None, role="test")
            tab.extend(role_tables(items, fields))
        log("seed_scored", model=model, seed=seed, heads=len(hashes), rows=len(tab))
    receipt = dict(scope=proof["scope"], model=model, axis=axis, source=sha256(fitting/"fit_complete.json"),
                   roles=sha256(file), inputs=sha256(pred/"infer_complete.json"), heads=hashes,
                   scores=write_rows(out/"scores.jsonl", tab), night=write_rows(out/"night.jsonl", alarms))
    if selected_only:
        receipt["coverage"] = "selected_both_grids"
    save(out/"scored.json", receipt)
    log("score_complete", model=model, rows=len(tab), alarms=len(alarms))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("roles", "fitting", "predictions", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--full-file-sensitivity", action="store_true", required=True)
    ap.add_argument("--selected-only", action="store_true")
    args = ap.parse_args()
    run(args.roles, args.fitting, args.predictions, args.out, selected_only=args.selected_only)
