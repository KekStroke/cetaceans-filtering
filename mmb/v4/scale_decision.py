"""Development-only decision for a possible larger scale comparison.

Use one predeclared classifier at both horizons. No test outcome enters this
code path. A positive decision is a resource allocation rule, not a p-value.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mmb import band_species, hiceas
from mmb.io import log, read, save, sha256
from mmb.species import fit

from .probes import check


def decide(metrics):
    if set(metrics) != {"accuracy", "ap"}:
        raise ValueError("two development outcomes required")
    if not all(
        np.isfinite(d["difference"]) and 0 <= d["positive_fraction"] <= 1 for d in metrics.values()
    ):
        raise ValueError("invalid decision data")
    if any(d["difference"] <= -0.01 + 1e-12 for d in metrics.values()):
        return False
    return any(
        d["difference"] >= 0.01 - 1e-12 and d["positive_fraction"] >= 0.8 for d in metrics.values()
    )


def paired(y, a, b, groups, measure):
    if not (len(y) == len(a) == len(b) == len(groups)) or len(set(groups)) < 2:
        raise ValueError("incomplete group support")

    def score(x, ix):
        if measure == "accuracy":
            return float((y[ix] == x[ix]).mean())
        if measure != "ap":
            raise ValueError("metric")
        if len(set(y[ix])) != 2:
            return None
        return float(average_precision_score(y[ix], x[ix]))

    all_rows = np.ones(len(y), dtype=bool)
    left, right = score(a, all_rows), score(b, all_rows)
    if left is None or right is None:
        raise ValueError("undefined primary outcome")
    leave = []
    for key in sorted(set(groups)):
        other = groups != key
        u, v = score(a, other), score(b, other)
        leave.append(
            dict(
                group=str(key),
                removed=int((~other).sum()),
                difference=None if u is None or v is None else v - u,
            )
        )
    successes = sum(d["difference"] is not None and d["difference"] > 0 for d in leave)
    return dict(
        n=len(y),
        small=left,
        full=right,
        difference=right - left,
        positive_fraction=successes / len(leave),
        groups=len(leave),
        leave_one_out=leave,
    )


def boing(folder, dev, width):
    meta = read(folder / "features.json")
    path = folder / "hiceas.npz"
    if sha256(path) != meta["hiceas"] or meta["physical_rate"] != 16000:
        raise ValueError("changed features")
    keys = sorted(dev)
    with np.load(path, allow_pickle=False) as z:
        index = {k: i for i, k in enumerate(z["id"].tolist())}
        if len(index) != len(z["id"]) or not set(keys) <= set(index):
            raise ValueError("window alignment")
        x = z["features"][[index[k] for k in keys]].astype(np.float64)
    if x.shape != (len(keys), width) or not np.isfinite(x).all():
        raise ValueError("feature validation")
    y = np.array([dev[k]["label"] for k in keys])
    roles = np.array([dev[k]["role"] for k in keys])
    fit_ids = roles == "train"
    held = roles == "dev"
    groups = np.array([dev[k]["group"] for k in keys])
    if (
        set(roles) != {"train", "dev"}
        or (fit_ids.sum(), held.sum()) != (4523, 1452)
        or set(groups[fit_ids]) & set(groups[held])
        or len(set(groups[held])) != 6
    ):
        raise ValueError("development calendar")
    scaler = StandardScaler().fit(x[fit_ids])
    probe = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=3000)
    probe.fit(scaler.transform(x[fit_ids]), y[fit_ids])
    if max(probe.n_iter_) == 3000:
        raise ValueError("convergence")
    return y[held], groups[held], probe.predict_proba(scaler.transform(x[held]))[:, 1]


def measure(root, roles, inputs, step):
    plan, y, tapes = band_species.cohort(roles, inputs, 16000)
    plan, mask = band_species.dev_only(plan)
    y, tapes = y[mask], tapes[mask]
    folds = np.asarray(plan["inner"][0]["fold"])
    tr, dv = np.flatnonzero(folds > 0), np.flatnonzero(folds == 0)
    if (len(tr), len(dv)) != (721, 288) or set(tapes[tr]) & set(tapes[dv]):
        raise ValueError("development split")
    windows = hiceas.windows(roles, True)
    shots, receipts, scores, ap = {}, {}, {}, {}
    for arm in ["small", "full"]:
        folder = root / arm / f"U{step}"
        depths, width = check(folder, step, "beats")
        x, digest = band_species.features(
            folder, inputs, 16000, 16000, plan["ids"], step == 10000, depths=depths, width=width
        )
        p, _ = fit(x[:, -1], y, tr, dv, 1.0, len(plan["classes"]))
        scores[arm] = p.argmax(axis=1)
        target, groups, ap[arm] = boing(folder, windows, width)
        receipts[arm] = dict(features=sha256(folder / "features.json"), checkpoint=digest)
        if arm == "small":
            shots = dict(target=target, groups=groups)
        elif not (
            np.array_equal(target, shots["target"]) and np.array_equal(groups, shots["groups"])
        ):
            raise ValueError("mismatched dev labels")
    if receipts["small"]["checkpoint"] == receipts["full"]["checkpoint"]:
        raise ValueError("identical checkpoints")
    metrics = dict(
        accuracy=paired(y[dv], scores["small"], scores["full"], tapes[dv], "accuracy"),
        ap=paired(shots["target"], ap["small"], ap["full"], shots["groups"], "ap"),
    )
    return dict(step=step, receipts=receipts, metrics=metrics)


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "roles", "inputs"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if sklearn.__version__ != "1.2.2":
        raise ValueError("scikit-learn version")
    out = Path(os.environ["MMB_OUT"])
    with threadpool_limits(limits=1):
        curves = [measure(args.root, args.roles, args.inputs, k) for k in (10000, 20000)]
    ok = decide(curves[-1]["metrics"])
    save(
        out / "decision.json",
        dict(
            curves=curves,
            signal=ok,
            development_only=True,
            roles=sha256(args.roles / "roles.json"),
            inputs=sha256(args.inputs / "pack.json"),
            c=1.0,
            block=12,
            horizon=20000,
            minimum_gain=0.01,
            excluded_loss=0.01,
            stability=0.8,
        ),
    )
    log("dev_complete", signal=ok, errors=0)


if __name__ == "__main__":
    main()
