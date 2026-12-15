"""Nested, group-safe sklearn species probes with a fixed global class order."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from .io import log, read, rows, save, sha256, write_rows

C_VALUES = (.01, .1, 1., 10.)
MAX_ITER = 3000
PERCH = "perch_v2_2"


def fit(x, labels, train, evaluate, c, classes):
    scaler = StandardScaler()
    z = scaler.fit_transform(x[train])
    probe = LogisticRegression(solver="lbfgs", C=c, class_weight="balanced",
                               multi_class="multinomial", max_iter=MAX_ITER)
    probe.fit(z, labels[train])
    # At the prespecified cap sklearn returns a fitted estimator and a
    # ConvergenceWarning. Keep the full candidate grid and report capped fits.
    if not (np.isfinite(probe.coef_).all() and np.isfinite(probe.intercept_).all()):
        raise FloatingPointError("non-finite logistic coefficients")
    probabilities = np.zeros((len(evaluate), classes), dtype=np.float64)
    probabilities[:, probe.classes_] = probe.predict_proba(scaler.transform(x[evaluate]))
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-8):
        raise FloatingPointError("invalid logistic probabilities")
    return probabilities, dict(mean=scaler.mean_, scale=scaler.scale_, intercept=probe.intercept_,
                               coef=probe.coef_, classes=probe.classes_, n_iter=probe.n_iter_)


def nested_fold(fold, features, y, classes, plan, depths, progress=None):
    outer = np.asarray(plan["outer"])
    inner = np.asarray(plan["inner"][fold]["fold"])
    if not np.array_equal(inner == -1, outer == fold):
        raise ValueError("outer test leaked into inner folds")
    validation, limits = [], []
    for depth, layer in zip(depths, features.transpose(1, 0, 2)):
        for c in C_VALUES:
            correct = []
            for k in range(3):
                train = np.flatnonzero((inner >= 0) & (inner != k))
                dev = np.flatnonzero(inner == k)
                if len(dev) == 0 or len(set(y[train])) < 2:
                    raise ValueError("insufficient support")
                proba, inner_state = fit(layer, y, train, dev, c, classes)
                if int(inner_state["n_iter"].max()) >= MAX_ITER:
                    limits.append(dict(depth=depth, C=c, inner=k))
                correct.append(float(np.mean(proba.argmax(1) == y[dev])))
            validation.append(dict(C=c, depth=depth, folds=correct, accuracy=float(np.mean(correct))))
            if progress:
                progress(fold, depth, c)
    best = min(validation, key=lambda v: (-v["accuracy"], v["C"], -v["depth"]))
    train, test = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
    if set(y[test]) - set(y[train]):
        raise ValueError("unseen outer class")
    probabilities, state = fit(features[:, depths.index(best["depth"])], y, train, test,
                               best["C"], classes)
    diagnostics = dict(max_iter=MAX_ITER, inner_limit=limits, inner_fits=3*len(validation),
                       outer_iter=int(state["n_iter"].max()))
    return test, probabilities, dict(fold=fold, candidates=validation, selected=best,
                                     optimization=diagnostics), state


def score(y, probabilities, k):
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-8):
        raise ValueError("invalid probabilities")
    predicted = probabilities.argmax(1)
    return dict(accuracy=float(np.mean(predicted == y)), macro_f1=float(f1_score(
        y, predicted, labels=np.arange(k), average="macro", zero_division=0)))


def evaluate(name, feature_dir, roles, grouping, out, workers=1, *, reference_clip=False):
    tic = time.monotonic()
    path = feature_dir / name
    receipt = read(path/"receipt.json")
    inputs = path/"index.jsonl"
    if (name != receipt["model"] or receipt["task"] != "species" or
            receipt["features_sha"] != sha256(path/"features.npy") or sha256(inputs) != receipt["index_sha"]):
        raise ValueError("feature receipt")
    embedding = np.load(path/"features.npy", allow_pickle=False)
    ids = [r["id"] for r in rows(inputs)]
    order = {v: i for i, v in enumerate(ids)}
    split_file = roles / ("species_" + grouping + ".json")
    meta = read(roles/"roles.json")
    if (sha256(split_file) != meta[split_file.stem] or
            sha256(roles/"species.jsonl") != meta["species"]):
        raise ValueError("cohort receipt")
    plan = read(split_file)
    records = [r for r in rows(roles/"species.jsonl") if r["id"] in order]
    expected = [r["id"] for r in records]
    if len(order) != len(ids) or len(ids) != len(records) or expected != plan["ids"]:
        raise ValueError("species ID mismatch")
    if embedding.shape[0] != len(order) or not np.isfinite(embedding).all():
        raise ValueError("invalid array")
    features = embedding[[order[i] for i in expected]].astype(np.float64)
    labels, y = np.unique([r["label"] for r in records], return_inverse=True)
    depths = receipt.get("depths", [3, 6, 9, 12])
    if reference_clip and (name != PERCH or grouping != "pcm_f32" or not receipt.get("reference")):
        raise ValueError("supplementary reference requires the correct clip protocol and checkpoint")
    if name == PERCH and (len(depths) != 1 or (grouping != "linked" and not reference_clip)):
        raise ValueError("Perch is only a reference on held-out tapes")
    if features.shape[1] != len(depths):
        raise ValueError("depths")
    outer = np.asarray(plan["outer"])
    if not all(len(set(outer[[r[grouping] == g for r in records]])) == 1
               for g in {r[grouping] for r in records}):
        raise ValueError("group leakage")
    proba = np.full((len(records), len(labels)), np.nan)
    coverage = np.zeros(len(y), dtype=int)
    folds = {}
    dst = out / name / grouping
    dst.mkdir(exist_ok=True, parents=True)
    last = time.monotonic()

    def progress(f, layer, c):
        nonlocal last
        now = time.monotonic()
        if now-last > 55:
            log("species_progress", model=name, split=grouping, fold=f, layer=layer, C=c)
            last = now

    log("species_start", model=name, split=grouping, count=len(records), workers=workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(nested_fold, k, features, y, len(labels), plan, depths, progress)
                   for k in range(5)]
        for future in as_completed(futures):
            ix, prob, fit_result, state = future.result()
            f = fit_result["fold"]
            proba[ix] = prob
            coverage[ix] += 1
            np.savez(dst / f"head_{f}.npz", **state)
            folds[str(f)] = fit_result
            save(dst/f"search_{f}.json", fit_result)
            log("fold_done", model=name, split=grouping, fold=f, seconds=time.monotonic()-tic)
    if not (coverage == 1).all():
        raise ValueError("not exactly one outer answer")
    values = score(y, proba, len(labels))
    hashes = dict(predictions=write_rows(dst/"predictions.jsonl", (
        dict(id=r["id"], group=r["joint"], fold=int(outer[i]), label=r["label"],
             p=proba[i].tolist(), predicted=labels[proba[i].argmax()]) for i, r in enumerate(records))),
        splits=sha256(split_file), features=receipt["features_sha"], cohort=meta["species"])
    by_class = {}
    for label in labels:
        sub = [r for r in records if r["label"] == label]
        by_class[label] = dict(clips=len(sub), tapes=len({r["tape"] for r in sub}))
    result = dict(model=name, reference=name == PERCH, grouping=grouping, classes=labels.tolist(),
                  clips=len(records), tapes=len({r["tape"] for r in records}), by_class=by_class,
                  selected=[folds[str(i)]["selected"] for i in range(5)], seconds=time.monotonic()-tic,
                  scores=values, hashes=hashes, sklearn=sklearn.__version__)
    save(dst/"scores.json", result)
    log("species_end", model=name, split=grouping, seconds=result["seconds"])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("roles", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--splits", nargs="+", default=("linked", "pcm_f32"))
    args = p.parse_args()
    if sklearn.__version__ != "1.2.2":
        raise ValueError("sklearn 1.2.2 required")
    if not 1 <= args.workers <= int(os.environ.get("MMB_CPU", os.cpu_count())):
        raise ValueError("worker budget")
    summary = []
    with threadpool_limits(limits=1):
        log("environment", sklearn=sklearn.__version__, pools=threadpool_info())
        for name in args.names:
            for split in args.splits:
                result = evaluate(name, args.features, args.roles, split, args.out, args.workers)
                summary.append(result)
                save(args.out/"summary.json", summary)
                if name == PERCH:
                    with (args.out/"watkins_species_reference.csv").open("w", encoding="utf8", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["model", "accuracy", "macro_f1", "clips", "tapes", "reason"])
                        writer.writerow([PERCH, result["scores"]["accuracy"], result["scores"]["macro_f1"],
                                         result["clips"], result["tapes"],
                                         "BEANS tasks used in model selection; test tape overlap unknown"])


if __name__ == "__main__":
    main()
