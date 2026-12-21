"""One frozen-probe selector for public encoders, animal2vec, bandwidth and SSL.

The estimator never sees any held-out labels. Inputs to select_arrays are a
matrix of *training* labels, a fixed inner assignment and features only. The
only way to obtain held-out probabilities is to pass a committed selection
to fit_final. A class is supported per held-out internal presentation.
"""
from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

GRID = (0.01, 0.1, 1.0, 10.0)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def serial(a):
    def enc(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))

    return (
        json.dumps(
            a,
            default=enc,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        + "\n"
    ).encode()


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def put(path, body):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(body)
    ensure(path.read_bytes() == body, "write verification")


def sig(arr):
    h = hashlib.sha256()
    for key, x in sorted(arr.items()):
        x = np.ascontiguousarray(x)
        h.update(serial([key, x.shape, x.dtype.str]))
        h.update(x.view(np.uint8))
    return h.hexdigest()


def archive(path, arr):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        np.savez(f, **arr)
    return sha(path.read_bytes())


def estimator(x, y, c, train_classes):
    """Refit scaler and regression for each C and inner fold. No validation labels."""
    ensure(len(np.unique(y)) > 1 and len(y) == len(x), "loss of train class support")
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    history = []
    for cap in (3000, 6000, 12000):
        clf = LogisticRegression(
            C=float(c),
            max_iter=cap,
            solver="lbfgs",
            class_weight="balanced",
            multi_class="multinomial",
            random_state=0,
            tol=1e-4,
        )
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            clf.fit(z, y)
        ensure(np.array_equal(train_classes, clf.classes_), "class mapping")
        ensure(
            np.isfinite(clf.coef_).all() and np.isfinite(clf.intercept_).all(), "non-finite probe"
        )
        reasons = [
            q.category.__name__ + ": " + str(q.message)[:195]
            for q in notes
            if not issubclass(q.category, FutureWarning)
        ]
        history.append((cap, int(clf.n_iter_.max()), reasons, clf))
        if not any(issubclass(q.category, ConvergenceWarning) for q in notes):
            break
    else:
        raise RuntimeError("unresolved nonconvergence at 12,000 iterations")
    a = dict(
        mean=scaler.mean_,
        scale=scaler.scale_,
        var=scaler.var_,
        coef=clf.coef_,
        intercept=clf.intercept_,
        classes=clf.classes_,
        steps=clf.n_iter_,
        n=np.array(len(y)),
        C=np.array(float(c)),
    )
    return scaler, history, a


def predict(fitted, xtest, n_classes):
    scaler, history, arr = fitted
    x = scaler.transform(xtest)
    prev = None
    details = []
    for cap, n_iter, notes, clf in history:
        p = np.zeros((len(x), n_classes), dtype="d")
        p[:, clf.classes_] = clf.predict_proba(x)
        ensure(
            np.isfinite(p).all() and (p >= 0).all() and np.max(abs(p.sum(1) - 1)) <= 1e-8,
            "probabilities",
        )
        info = dict(limit=cap, n_iter=n_iter, warnings=notes)
        if prev is not None:
            info.update(
                changed=int((prev.argmax(1) != p.argmax(1)).sum()),
                max_abs=float(abs(p - prev).max()),
            )
        prev = p
        details.append(info)
    return p, details


def select_arrays(train_ids, X, y, inner, depths, classes, *, grid=None, out=None, keep_prob=False):
    """Only training arrays may enter this function. Inner labels are allowed here."""
    ensure(
        len(train_ids) == len(set(train_ids)) == len(y) == len(inner) == len(X),
        "duplicate or missing training IDs",
    )
    ensure(set(inner.tolist()) == {0, 1, 2}, "missing inner fold")
    ensure(X.ndim == 3 and X.shape[1] == len(depths) == len(set(depths)), "feature axis")
    ensure(np.isfinite(X).all(), "invalid features")
    design = []
    support = np.zeros(len(y), bool)
    for k in range(3):
        fit = np.flatnonzero(inner != k)
        dev = np.flatnonzero(inner == k)
        known = np.unique(y[fit])
        support[dev] = np.isin(y[dev], known)
        design.append((fit, dev, known))
    den = int(support.sum())
    ensure(den > 0, "empty supported denominator")
    candidates = []
    outputs = []
    all_scores = []
    history = []
    coefs = {}
    grid = grid if grid is not None else [(d, c) for d in depths for c in GRID]
    for h, (d, c) in enumerate(grid):
        layer = depths.index(d)
        correct = []
        supported = []
        ns = []
        all_correct = []
        warnings_count = 0
        steps = []
        head_keys = []
        local = np.full(len(y), -1, dtype=np.int16)
        scores = np.zeros((len(y), len(classes)), dtype=np.float32) if keep_prob else None
        for k, (tr, ix, known) in enumerate(design):
            model = estimator(X[tr, layer], y[tr], c, known)
            probs, log = predict(model, X[ix, layer], len(classes))
            local[ix] = probs.argmax(1)
            if keep_prob:
                scores[ix] = probs
            exact = local[ix] == y[ix]
            correct.append(int((exact & support[ix]).sum()))
            supported.append(int(support[ix].sum()))
            ns.append(len(ix))
            all_correct.append(int(exact.sum()))
            hd = sig(model[2])
            head_keys.append(hd)
            if out is not None:
                coefs.update({f"g{h:02d}_k{k}_{name}": val for name, val in model[2].items()})
            warnings_count += sum(len(t["warnings"]) for t in log)
            steps.append(log[-1]["n_iter"])
            if len(log) > 1 or log[0]["warnings"]:
                history.append(dict(h=h, depth=d, C=c, split=k, history=log))
        ensure(
            (local >= 0).all() and sum(supported) == den, "incomplete or candidate-dependent mask"
        )
        outputs.append(local)
        if keep_prob:
            all_scores.append(scores)
        cand = dict(
            index=h,
            depth=int(d),
            C=float(c),
            correct=sum(correct),
            denominator=den,
            n=len(y),
            pooled=sum(correct) / den,
            fold_mean=float(np.mean(np.array(all_correct) / ns)),
            supported_mean=float(np.mean(np.array(correct) / np.array(supported)))
            if min(supported) > 0
            else None,
            correct_by_split=correct,
            all_by_split=all_correct,
            supported_by_split=supported,
            n_by_split=ns,
            warnings=warnings_count,
            steps=steps,
            heads=head_keys,
        )
        candidates.append(cand)

    def pick(key):
        return max(candidates, key=lambda q: (q[key], -q["C"], q["depth"]))

    best = pick("correct")
    selected = best["index"]
    alternatives = dict(
        v4_fold_mean=pick("fold_mean")["index"],
        mean_supported=pick("supported_mean")["index"] if min(supported) > 0 else None,
        tied=[r["index"] for r in candidates if r["correct"] == best["correct"]],
    )
    info = dict(
        candidates=candidates, selected=best, alternatives=alternatives, convergence=history
    )
    if out is not None:
        out = Path(out)
        info["weights_sha"] = archive(out / "inner_fit.npz", coefs)
        del coefs
        values = dict(
            ids=np.array(train_ids),
            inner=inner,
            truth=y,
            classes=np.array(classes),
            supported=support,
            pred=np.stack(outputs),
        )
        if keep_prob:
            values["proba"] = np.stack(all_scores)
        info["oof_sha"] = archive(out / "inner_oof.npz", values)
    return {
        **info,
        "dev_ids": list(train_ids),
        "inner_predictions": np.asarray(classes)[outputs[selected]].tolist(),
        "supported": support.tolist(),
        "inner_folds": inner.tolist(),
    }


def fit_final(X, y, chosen, depths, classes, train_ids, *, out=None):
    layer = depths.index(chosen["depth"])
    ensure(np.array_equal(np.unique(y), np.arange(len(classes))), "unseen class in external train")
    fit = estimator(X[:, layer], y, chosen["C"], np.arange(len(classes)))
    head = {
        **fit[2],
        "class_names": np.array(classes),
        "ids": np.asarray(train_ids),
        "depth": np.array(chosen["depth"]),
    }
    fit_sha = archive(Path(out) / "outer_fit.npz", head) if out is not None else None
    return layer, fit, sig(head), fit_sha


def select(
    ids,
    X,
    depths,
    plan,
    protocol,
    cohort_ids,
    outer,
    fixed=False,
    dev_only=False,
    *,
    out=None,
    fixed_layer=None,
    fixed_c=0.1,
    keep_prob=False,
):
    """By ID, inherit the existing folds into a class subset. No split is recomputed.

    fixed=True with dev_only=True evaluates a single predeclared candidate on
    the three inner splits (e.g. 12/C=1); with dev_only=False it fits just one
    external head. Do not infer the cohort from all labels in a caller.
    """
    depths = list(map(int, depths))
    ids = list(ids)
    roster = list(plan["ids"])
    a = plan["plans"][protocol]
    ensure(len(ids) == len(set(ids)) == len(X), "duplicate or missing feature IDs")
    ensure(len(roster) == len(set(roster)), "duplicate fold IDs")
    ensure(0 <= outer < 5, "outer index")
    if cohort_ids is None:
        cohort_ids = set(roster)
    else:
        cohort_ids = set(cohort_ids)
    ids_lut = {k: i for i, k in enumerate(ids)}
    use = [i for i, k in enumerate(roster) if k in cohort_ids]
    ensure(len(use) == len(cohort_ids) > 0, "cohort outside plan")
    groups = np.asarray(a["groups"])[use]
    test = np.asarray(a["outer"])[use] == outer
    inner = np.asarray(a["inner"][outer]["fold"])[use]
    ensure(np.array_equal(inner == -1, test) and test.any() and (~test).any(), "outer mask")
    ensure(not set(groups[test]) & set(groups[~test]), "leaked group in outer")
    for f in range(3):
        ensure(
            not set(groups[inner == f]) & set(groups[(inner != f) & ~test]), "leaked group in inner"
        )
    fit = [i for i, held in zip(use, test) if not held]
    train_ids = [roster[i] for i in fit]
    classes, y = np.unique([plan["labels"][i] for i in fit], return_inverse=True)
    # Deliberately no plan['labels'][i] access for any external item.
    if "cohort_classes" in plan:
        ensure(classes.tolist() == sorted(plan["cohort_classes"]), "lost class in train")
    y = y.astype(int, copy=False)
    Xtr = np.ascontiguousarray(X[[ids_lut[s] for s in train_ids]], dtype=np.float64)
    ensure(
        Xtr.ndim == 3 and Xtr.shape[1] == len(depths) and np.isfinite(Xtr).all(),
        "feature shape/dtype",
    )
    if out is not None:
        out = Path(out)
    if fixed_layer is None:
        fixed_layer = 6 if 6 in depths else max(depths)
    c0 = dict(depth=int(fixed_layer), C=float(fixed_c))
    if fixed:
        ensure(fixed_layer in depths, "fixed layer not available")
    if not fixed or dev_only:
        info = select_arrays(
            train_ids,
            Xtr,
            y,
            inner[~test],
            depths,
            classes,
            grid=[(fixed_layer, fixed_c)] if fixed else None,
            out=out,
            keep_prob=keep_prob,
        )
    else:
        info = dict(
            selected=c0,
            candidates=[],
            alternatives={},
            convergence=[],
            dev_ids=[],
            inner_predictions=[],
            supported=[],
            inner_folds=[],
        )
    summary = {
        k: v
        for k, v in info.items()
        if k not in ("dev_ids", "inner_predictions", "supported", "inner_folds")
    }
    summary.update(
        protocol=protocol,
        outer=int(outer),
        classes=classes.tolist(),
        train_ids_sha=sha(serial(train_ids)),
        depths=depths,
        fixed=bool(fixed),
        dev_only=bool(dev_only),
        train_hash=sig(dict(x=Xtr, y=y, inner=inner[~test])),
    )
    body = serial(summary)
    info.update(
        selection_sha=sha(body),
        classes=classes.tolist(),
        test_ids=[],
        predictions=[],
        proba=None,
        head_sha=None,
    )
    if out is not None:
        put(out / "selection.json", body)
    if dev_only:
        return info
    layer, fit, head_sha, file_sha = fit_final(
        Xtr, y, info["selected"], depths, classes, train_ids, out=out
    )
    # The choice and fit have both been persisted before looking up test features.
    held = [roster[i] for i, flag in zip(use, test) if flag]
    test_rows = [ids_lut[s] for s in held]
    xtest = np.ascontiguousarray(X[test_rows, layer], dtype=np.float64)
    ensure(np.isfinite(xtest).all(), "invalid evaluation feature")
    p, history = predict(fit, xtest, len(classes))
    info.update(
        test_ids=held,
        predictions=classes[p.argmax(1)].tolist(),
        proba=p,
        head_sha=head_sha,
        outer_history=history,
        fit_sha=file_sha,
    )
    if out is not None:
        info["posterior_sha"] = archive(
            out / "posterior.npz",
            dict(ids=np.asarray(held), classes=classes, proba=p, pred=p.argmax(1)),
        )
        put(
            out / "complete.json",
            serial(
                {
                    k: info[k]
                    for k in (
                        "selection_sha",
                        "head_sha",
                        "outer_history",
                        "fit_sha",
                        "posterior_sha",
                    )
                }
            ),
        )
    return info
