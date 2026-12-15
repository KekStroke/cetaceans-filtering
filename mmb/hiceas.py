"""Day-blocked HICEAS probes. The eight test dates never participate in a fit."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .io import key, log, read, rows, save, sha256, write_rows
from .uncertainty import draws, finite, interval

C_VALUES = (.01, .1, 1., 10.)
EXPECTED = {"train": (26, 413, 4523, 198), "dev": (6, 132, 1452, 513), "test": (8, 132, 1452, 393)}


def windows(folder, interim):
    source = folder/"hiceas.jsonl"
    if sha256(source) != read(folder/"roles.json")["hiceas"]:
        raise ValueError("HICEAS roles changed")
    result, day_roles, files = {}, {}, Counter()
    for r in rows(source):
        group, role = r["group"], r["role"]
        if role != day_roles.setdefault(group, role) or r["rate"] != 22050:
            raise ValueError("date leakage or clock mismatch")
        if interim and role == "test":
            continue
        files[role] += 1
        count = max(0, (r["frames"]-220500)//110250+1)
        if count != len(r["labels"]):
            raise ValueError("window count")
        for j, label in enumerate(r["labels"]):
            uid = key("boing", r["id"], 5*j)
            if uid in result:
                raise ValueError("duplicate window")
            result[uid] = dict(wav=r["id"], start_s=5*j, group=group, role=role, label=label)
    for role, expected in EXPECTED.items():
        if interim and role == "test":
            continue
        local = [r for r in result.values() if r["role"] == role]
        actual = (len(set(r["group"] for r in local)), files[role], len(local), sum(r["label"] for r in local))
        if actual != expected:
            raise ValueError((role, actual))
    return result


def weighted_ap(y, scores, day, weights):
    """Pool all windows, repeat *whole* dates and collapse exact prediction ties."""
    y, scores, day = map(np.asarray, (y, scores, day))
    weights = np.asarray(weights)
    if not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid AP input")
    order = np.argsort(-scores, kind="stable")
    target = y[order]
    ends = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
    answer = np.full(len(weights), np.nan)
    for a in range(0, len(weights), 128):
        w = weights[a:a+128, day[order]].astype(np.float64)
        hit = (target*w).cumsum(axis=1)[:, ends]
        count = w.cumsum(axis=1)[:, ends]
        precision = np.divide(hit, count, out=np.zeros_like(hit), where=count > 0)
        mass = np.diff(hit, axis=1, prepend=0)
        numerator = np.sum(mass*precision, axis=1)
        answer[a:a+len(w)] = np.divide(numerator, hit[:, -1], out=np.full(len(w), np.nan),
                                        where=hit[:, -1] > 0)
    return answer


def verdict(bounds, supported=True):
    if not supported or bounds["low"] is None:
        return "insufficient_support"
    if bounds["low"] > -.02:
        return "sufficient"
    if bounds["high"] < -.02:
        return "loss_exceeds_margin"
    return "inconclusive"


def paired(y, narrow, wide, dates):
    dates = np.asarray(dates).astype(str)
    names, sample = draws(dates)
    days = np.array([names.index(d) for d in dates])
    fixed = np.ones((len(names)+1, len(names)), dtype=int)
    fixed[1:] -= np.eye(len(names), dtype=int)
    weights = np.concatenate((fixed, sample))
    a, b = [weighted_ap(y, v, days, weights) for v in (narrow, wide)]
    direct = [average_precision_score(y, v) for v in (narrow, wide)]
    np.testing.assert_allclose([a[0], b[0]], direct, rtol=1e-12)
    delta = a-b
    start = len(fixed)
    bounds = interval(delta[start:])
    dropped = [dict(day=d, ap8=finite(a[i]), ap16=finite(b[i]), delta=finite(delta[i]))
               for i, d in enumerate(names, 1)]
    supported = len(names) == 8 and len(set(dates[np.asarray(y) == 1])) > 1
    summary = dict(dates=names, windows=len(y), positives=int(sum(y)), prevalence=float(np.mean(y)),
                   ap8=direct[0], ap16=direct[1], delta=delta[0], margin=.02, interval=bounds,
                   intervals=dict(ap8=interval(a[start:]), ap16=interval(b[start:])),
                   leave_out=dropped, verdict=verdict(bounds, supported), seed=2027)
    return summary, dict(day_counts=sample, ap8=a[start:], ap16=b[start:])


def select(features, target, train, dev):
    if np.any(train & dev) or set(target[train]) != {0, 1} or set(target[dev]) != {0, 1}:
        raise ValueError("empty support or leaked roles")
    scaler = StandardScaler()
    x = scaler.fit_transform(features[train])
    z = scaler.transform(features[dev])
    probes, scores = {}, []
    for c in C_VALUES:
        probe = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=3000)
        probe.fit(x, target[train])
        if max(probe.n_iter_) == 3000:
            raise RuntimeError("HICEAS fit did not converge")
        prediction = probe.predict_proba(z)[:, 1]
        scores.append(dict(c=c, ap=float(average_precision_score(target[dev], prediction))))
        probes[c] = probe
    best = min(scores, key=lambda r: (-r["ap"], r["c"]))
    return scaler, probes[best["c"]], dict(grid=scores, best=best)


def evaluate(folder, cohort, out, band, interim, *, width=1024):
    receipt = read(folder/"features.json")
    expected = 10000 if interim else 20000
    f = folder/"hiceas.npz"
    if (receipt["update"] != expected or receipt["band"] != band or receipt["physical_rate"] != band
            or receipt["interim"] != interim or sha256(f) != receipt["hiceas"]):
        raise ValueError("wrong checkpoint, rate or feature digest")
    with np.load(f, allow_pickle=False) as z:
        ids = z["id"].tolist()
        x = z["features"].astype(np.float64)
    if set(ids) != set(cohort) or len(ids) != len(cohort) or x.shape != (len(ids), width) or not np.isfinite(x).all():
        raise ValueError("unexpected HICEAS embeddings")
    order = np.argsort(ids)
    ids = np.asarray(ids)[order]
    x = x[order]
    y = np.array([cohort[i]["label"] for i in ids])
    role = np.array([cohort[i]["role"] for i in ids])
    scaler, probe, details = select(x, y, role == "train", role == "dev")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out/"head.npz", mean=scaler.mean_, scale=scaler.scale_, coef=probe.coef_, intercept=probe.intercept_)
    save(out/"lock.json", dict(selection=details, features=sha256(folder/"features.json"),
                               head=sha256(out/"head.npz"), checkpoint=receipt["student_sha256"]))
    scoring = role == ("dev" if interim else "test")
    score = probe.predict_proba(scaler.transform(x[scoring]))[:, 1]
    table = [dict(id=str(i), probability=float(v), **cohort[i]) for i, v in zip(ids[scoring], score)]
    report = dict(band=band, interim=interim, threshold_free=True, selection=details,
                  ap=float(average_precision_score(y[scoring], score)), prevalence=float(y[scoring].mean()),
                  windows=len(score), predictions=write_rows(out/"scored.jsonl", table),
                  lock=sha256(out/"lock.json"))
    save(out/"score.json", report)
    log("hiceas", band=band, split="dev" if interim else "test", ap=report["ap"], n=len(score))
    return table


def run(roles, folders, out, interim):
    cohort = windows(roles, interim)
    tables = {}
    with threadpool_limits(limits=1):
        for band, folder in folders.items():
            tables[band] = evaluate(folder, cohort, out/str(band), band, interim)
    if interim:
        save(out/"dev.json", dict(exploratory=True, bands=sorted(folders), test_opened=False))
        return
    a, b = tables[8000], tables[16000]
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("unpaired test")
    summary, resamples = paired(np.array([r["label"] for r in a]), np.array([r["probability"] for r in a]),
                                np.array([r["probability"] for r in b]), np.array([r["group"] for r in a]))
    np.savez(out/"bootstrap.npz", **resamples)
    save(out/"paired.json", dict(summary, draws=sha256(out/"bootstrap.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roles", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--b8", type=Path)
    parser.add_argument("--b16", type=Path)
    parser.add_argument("--interim", action="store_true")
    opt = parser.parse_args()
    active = {b: p for b, p in [(8000, opt.b8), (16000, opt.b16)] if p}
    if not active or (not opt.interim and len(active) != 2):
        parser.error("Final evaluation requires both diagonal checkpoints")
    run(opt.roles, active, opt.out, opt.interim)
