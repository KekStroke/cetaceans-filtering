"""Independent validation-selected probes for each official session split."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from mmb.hiceas import weighted_ap
from mmb.io import log, read, rows, save, sha256, write_rows
from mmb.species import MAX_ITER, fit
from mmb.uncertainty import draws, interval, ratio

GRID = (0.01, 0.1, 1.0, 10.0)


def threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)[:-1]
    return float(t[np.flatnonzero(f == f.max())[-1]])


def summarize(y, prob, sessions, labels, cut=None):
    k = len(labels)
    if set(y) != set(range(k)):
        raise ValueError("test support")
    pred = (prob >= cut).astype(int) if cut is not None else prob.argmax(1)
    levels, weights = draws(sessions)
    ix = np.array([levels.index(s) for s in sessions])
    cm = np.zeros((len(levels), k, k), np.int64)
    np.add.at(cm, (ix, y, pred), 1)
    b = (weights @ cm.reshape(len(levels), -1)).reshape(len(weights), k, k)
    support = b.sum(2)
    tp = b.diagonal(axis1=1, axis2=2)
    acc = ratio(tp.sum(1), support.sum(1))
    f = ratio(2 * tp, support + b.sum(1))
    macro = f.mean(1)
    macro[(support == 0).any(1)] = np.nan
    result = dict(
        sessions=len(levels),
        n=len(y),
        confusion=cm.sum(0).tolist(),
        accuracy=float((pred == y).mean()),
        accuracy95=interval(acc),
        macro_f1=float(f1_score(y, pred, average="macro", labels=np.arange(k), zero_division=0)),
        macro95=interval(macro),
        labels=labels,
    )
    if cut is not None:
        ap = weighted_ap(y, prob, ix, weights)
        result.update(
            cut=cut,
            f1=float(f1_score(y, pred, zero_division=0)),
            f1_95=interval(f[:, 1]),
            prevalence=float(y.mean()),
            ap=float(average_precision_score(y, prob)),
            ap95=interval(ap),
            auc=float(roc_auc_score(y, prob)),
        )
    return result


def task_index(data, task, count):
    subset = [r for r in data if r["task"] == task and r["use"]]
    splits = [
        np.asarray([i for i, r in enumerate(subset) if r["role"] == role], np.int64)
        for role in ("train", "validation", "test")
    ]
    groups = [{subset[i]["session"] for i in z} for z in splits]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("session overlap")
    if len(subset) != sum(map(len, splits)) or len({r["id"] for r in subset}) != len(subset):
        raise ValueError("manifest")
    for z in splits:
        if set(subset[i]["label"] for i in z) != set(range(count)):
            raise ValueError("class coverage")
    return subset, splits


def evaluate(features, depths, data, task, labels, out, raw=False):
    binary = task == "binary"
    if raw and not binary:
        raise ValueError("Fixed activity scores support detection only")
    subset, (train, dev, test) = task_index(data, task, len(labels))
    ix = np.array([r["ix"] for r in subset])
    x = features[ix].astype(np.float64)
    if x.ndim != 3 or len(depths) != x.shape[1] or not np.isfinite(x).all():
        raise ValueError("feature contract")
    y = np.full(len(subset), -1, dtype=np.int64)
    for i in np.concatenate((train, dev)):
        y[i] = subset[i]["label"]
    out.mkdir(parents=True, exist_ok=False)
    tic = time.monotonic()
    if raw:
        prediction = x[:, 0, 0]
        cut = threshold(y[dev], prediction[dev])
        locked = dict(
            cut=cut, dev=float(average_precision_score(y[dev], prediction[dev])), fixed=True
        )
        save(out / "lock.json", locked)
        score = prediction[test]
    else:

        def candidate(pair):
            layer, c = pair
            p, state = fit(x[:, layer], y, train, dev, c, len(labels))
            value = (
                average_precision_score(y[dev], p[:, 1])
                if binary
                else f1_score(
                    y[dev],
                    p.argmax(1),
                    labels=np.arange(len(labels)),
                    average="macro",
                    zero_division=0,
                )
            )
            iterations = int(state["n_iter"].max())
            return (
                dict(
                    depth=depths[layer],
                    layer=layer,
                    c=c,
                    metric=float(value),
                    iterations=iterations,
                    capped=iterations >= MAX_ITER,
                ),
                state,
                p,
            )

        grid = [(j, c) for j in range(len(depths)) for c in GRID]
        trials = []
        best = None
        last = tic
        with ThreadPoolExecutor(min(2, int(os.environ["MMB_CPU"]))) as pool:
            for point, state, p in pool.map(candidate, grid):
                trials.append(point)
                preference = (point["metric"], -point["c"], point["depth"])
                if best is None or preference > best[0]:
                    best = preference, point, state, p
                if time.monotonic() - last > 55:
                    last = time.monotonic()
                    log(
                        "whistle_search",
                        model=out.parent.name,
                        task=task,
                        depth=point["depth"],
                        c=point["c"],
                    )
        _, choice, state, p = best
        cut = threshold(y[dev], p[:, 1]) if binary else None
        np.savez(out / "head.npz", **state)
        save(
            out / "lock.json",
            dict(
                candidates=trials,
                choice=choice,
                cut=cut,
                head=sha256(out / "head.npz"),
                train=len(train),
                val=len(dev),
                test=len(test),
                test_labels_used=False,
            ),
        )
        # Apply exactly the selected coefficients without training on validation.
        audit_ix = np.concatenate((dev, test))
        logits = ((x[audit_ix, choice["layer"]] - state["mean"]) / state["scale"]) @ state[
            "coef"
        ].T + state["intercept"]
        if binary and logits.shape[1] == 1:
            logits = np.column_stack((-logits[:, 0], logits[:, 0]))
        t = np.exp(logits - logits.max(1, keepdims=True))
        score = t / t.sum(1, keepdims=True)
        np.testing.assert_allclose(score[: len(dev)], p, atol=1e-8, rtol=1e-7)
        score = score[len(dev) :]
        if binary:
            score = score[:, 1]
    truth = np.array([subset[i]["label"] for i in test])
    result = summarize(truth, score, [subset[i]["session"] for i in test], labels, cut)
    details = write_rows(
        out / "predictions.jsonl",
        (
            dict(id=subset[j]["id"], session=subset[j]["session"], truth=int(v), score=h.tolist())
            for j, v, h in zip(test, truth, score)
        ),
    )
    result.update(
        lock=sha256(out / "lock.json"), predictions=details, seconds=time.monotonic() - tic
    )
    save(out / "score.json", result)
    log(
        "whistle_probe",
        model=out.parent.name,
        task=task,
        metric=result.get("ap", result["macro_f1"]),
        seconds=result["seconds"],
        errors=0,
    )
    return result


def controls(path, receipt, data):
    if sha256(path / "diagnostic.npz") != receipt["diagnostic"]:
        raise ValueError("invalid controls")
    with np.load(path / "diagnostic.npz", allow_pickle=False) as h:
        yield "spectrum", h["spectrum"][:, None, :], [0], False
        values = h["scores"]
        names = h["id"].tolist()
    duration = np.array([v["16000"][1] / 16000 for v in rows(path / "samples.jsonl")])
    yield "duration", duration[:, None, None], [0], False
    subset = [r for r in data if r["task"] == "binary"]
    if names != [q["id"] for q in subset]:
        raise ValueError("incorrect detection order")
    learned = values[[j for j, r in enumerate(subset) if r["role"] == "train" and r["use"]], :5]
    med = np.median(learned, 0)
    mad = np.maximum(1.4826 * np.median(np.abs(learned - med), 0), [1.0, 1.0, 0.5, 0.01, 1.0])
    z = np.clip((values[:, :5] - med) / mad, -4, 4)
    for name, result in (
        ("rms", z[:, 0].copy()),
        ("activity", z @ np.array([0.1, 0.1, 0.3, 0.25, 0.25])),
    ):
        result[values[:, 5] > 0] = -5
        a = np.zeros((len(duration), 1, 1))
        a[[r["ix"] for r in subset], 0, 0] = result
        yield name, a, [0], True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("view", type=Path)
    p.add_argument("models", nargs="*", type=Path)
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    base = Path(os.environ["MMB_OUT"])
    out = base / "whistles"
    receipt = read(args.view / "pack.json")
    meta = read(args.source / "receipt.json")
    if (
        sha256(args.source / "roles.jsonl") != meta["index"]
        or receipt["whistles"] != meta["index"]
        or sha256(args.view / "ids.jsonl") != receipt["ids"]
        or sha256(args.view / "samples.jsonl") != receipt["samples"]
        or sklearn.__version__ != "1.2.2"
    ):
        raise ValueError("immutable role and view contracts")
    data = list(rows(args.source / "roles.jsonl"))
    order = list(rows(args.view / "ids.jsonl"))
    if len(order) != len(data) or len(data) != receipt["n"]:
        raise ValueError("incomplete role index")
    for q, r in zip(order, data):
        if q["id"] != r["id"] or not 0 <= q["ix"] < receipt["unique"]:
            raise ValueError("order")
        r.update(ix=q["ix"])
    results = {}

    def run(name, x, depths, raw, evidence):
        if name in results or x.shape[0] != receipt["unique"]:
            raise ValueError("model or cohort")
        scores = {}
        for task, labels in meta["classes"].items():
            if raw and task != "binary":
                continue
            if name == "duration" and task == "binary":
                continue
            scores[task] = evaluate(x, depths, data, task, labels, out / name / task, raw)
        results[name] = dict(evidence=evidence, scores=scores)
        save(base / "whistle_summary.json", results)

    with threadpool_limits(limits=1):
        if args.controls:
            for case in controls(args.view, receipt, data):
                run(*case, receipt["diagnostic"])
        for model in args.models:
            proof = read(model / "receipt.json")
            if (
                proof["model"] != model.name
                or proof["pack"] != sha256(args.view / "pack.json")
                or proof["features"] != sha256(model / "features.npy")
            ):
                raise ValueError("feature origin")
            x = np.load(model / "features.npy", allow_pickle=False, mmap_mode="r")
            run(model.name, x, proof["depths"], False, sha256(model / "receipt.json"))
    if not results:
        raise ValueError("no models")
    save(
        base / "whistle_verified.json",
        dict(
            roles=meta["index"],
            pack=sha256(args.view / "pack.json"),
            scores=sha256(base / "whistle_summary.json"),
            models=list(results),
            sklearn=sklearn.__version__,
        ),
    )
    log("whistle_end", models=len(results), errors=0)


if __name__ == "__main__":
    main()
