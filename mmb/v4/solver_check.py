"""Sensitivity to a larger L-BFGS budget, reusing uncapped species fits.

Primary results are immutable. The sensitivity run has a distinct output
directory and recomputes only the affected inner fits and final decisions.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from mmb import species
from mmb.io import log, read, rows, save, sha256

PRIMARY = 3000
EXTENDED = 12000


def require(ok, field):
    if not ok:
        raise ValueError(field)


def chosen(grid):
    return min(grid, key=lambda v: (-v["accuracy"], v["C"], -v["depth"]))


def validate_grid(search, depths):
    grid = search["candidates"]
    opt = search["optimization"]
    pairs = [(c["depth"], c["C"]) for c in grid]
    require(pairs == [(d, c) for d in depths for c in species.C_VALUES], "incomplete search")
    for v in grid:
        require(
            len(v["folds"]) == 3
            and all(0 <= n <= 1 for n in v["folds"])
            and float(np.mean(v["folds"])) == v["accuracy"],
            "validation folds",
        )
    require(chosen(grid) == search["selected"], "validation decision")
    require(
        opt["max_iter"] == PRIMARY
        and opt["inner_fits"] == 3 * len(grid)
        and 0 < opt["outer_iter"] <= PRIMARY,
        "budget",
    )
    limited = [(t["depth"], t["C"], t["inner"]) for t in opt["inner_limit"]]
    require(
        len(set(limited)) == len(limited)
        and all((d, c) in pairs and k in range(3) for d, c, k in limited),
        "invalid list of capped fits",
    )
    return limited


def replay(features, y, classes, plan, depths, folder, fold, scores, baseline):
    search_file = folder / f"search_{fold}.json"
    search = read(search_file)
    require(
        search["fold"] == fold and scores["selected"][fold] == search["selected"], "fold selection"
    )
    limits = validate_grid(search, depths)
    original = search["selected"]
    grid = search["candidates"]
    outer = np.asarray(plan["outer"])
    inner = np.asarray(plan["inner"][fold]["fold"])
    require(
        np.array_equal(inner == -1, outer == fold) and set(inner) == {-1, 0, 1, 2}, "outer leakage"
    )
    refit = []
    last = time.monotonic()
    for d, c, k in limits:
        layer = features[:, depths.index(d)]
        tr = np.flatnonzero((inner >= 0) & (inner != k))
        dev = np.flatnonzero(inner == k)
        p, state = species.fit(layer, y, tr, dev, c, classes)
        v = next(v for v in grid if v["depth"] == d and v["C"] == c)
        before = v["folds"][k]
        value = float(np.mean(p.argmax(1) == y[dev]))
        v["folds"][k] = value
        v["accuracy"] = float(np.mean(v["folds"]))
        refit.append(
            dict(depth=d, C=c, inner=k, before=before, after=value, n=int(state["n_iter"].max()))
        )
        if time.monotonic() - last > 55:
            log("replay", split=folder.name, fold=fold, done=len(refit), total=len(limits))
            last = time.monotonic()
    new = chosen(grid)
    changed = (new["depth"], new["C"]) != (original["depth"], original["C"])
    head = folder / f"head_{fold}.npz"
    with np.load(head, allow_pickle=False) as z:
        n = int(z["n_iter"].max())
    require(n == search["optimization"]["outer_iter"], "final iteration count")
    train, test = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
    require(not set(y[test]) - set(y[train]), "missing training class")
    redo = changed or n >= PRIMARY
    if redo:
        probs, state = species.fit(
            features[:, depths.index(new["depth"])], y, train, test, new["C"], classes
        )
        after = int(state["n_iter"].max())
    else:
        probs, after = baseline[test], n
    log("sensitivity_fold", split=folder.name, fold=fold, count=len(refit), outer=after)
    return (
        test,
        probs,
        dict(
            fold=fold,
            search=sha256(search_file),
            head=sha256(head),
            refit=refit,
            before=original,
            after=new,
            changed=changed,
            outer_old=n,
            outer_new=after,
            outer_redone=redo,
        ),
    )


def audit(args, split):
    folder = args.scores / args.name / split
    scores = read(folder / "scores.json")
    rolemap = read(args.roles / "roles.json")
    meta = read(args.features / args.name / "receipt.json")
    feat = args.features / args.name
    path = args.roles / ("species_" + split + ".json")
    pred = folder / "predictions.jsonl"
    require(
        scores["hashes"]
        == dict(
            predictions=sha256(pred),
            splits=sha256(path),
            features=sha256(feat / "features.npy"),
            cohort=sha256(args.roles / "species.jsonl"),
        ),
        "primary hashes",
    )
    require(
        meta["task"] == "species"
        and meta["model"] == scores["model"] == args.name
        and scores["grouping"] == split
        and scores["sklearn"] == sklearn.__version__
        and sha256(feat / "index.jsonl") == meta["index_sha"]
        and scores["hashes"]["features"] == meta["features_sha"]
        and scores["hashes"]["splits"] == rolemap[path.stem]
        and scores["hashes"]["cohort"] == rolemap["species"],
        "inputs",
    )
    plan = read(path)
    ids = [r["id"] for r in rows(feat / "index.jsonl")]
    order = {k: i for i, k in enumerate(ids)}
    entries = [r for r in rows(args.roles / "species.jsonl") if r["id"] in order]
    primary = list(rows(pred))
    require(
        len(ids) == len(order) == len(entries) == scores["clips"] == len(primary)
        and [r["id"] for r in entries] == [r["id"] for r in primary] == plan["ids"],
        "coverage",
    )
    groups = {}
    for i, (r, p) in enumerate(zip(entries, primary)):
        require(
            r["label"] == p["label"]
            and r["joint"] == p["group"]
            and p["fold"] == plan["outer"][i] == groups.setdefault(r[split], p["fold"]),
            "groups",
        )
    classes, y = np.unique([r["label"] for r in entries], return_inverse=True)
    require(list(classes) == scores["classes"], "class order")
    base = np.asarray([r["p"] for r in primary])
    check = species.score(y, base, len(classes))
    require(
        check == scores["scores"]
        and [p["predicted"] for p in primary] == list(classes[base.argmax(1)]),
        "primary score",
    )
    emb = np.load(feat / "features.npy", allow_pickle=False)
    depths = meta["depths"]
    require(emb.shape[:2] == (len(ids), len(depths)) and np.isfinite(emb).all(), "geometry")
    features = emb[[order[r["id"]] for r in entries]].astype(np.float64)
    extended = np.full_like(base, np.nan)
    folds = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(replay, features, y, len(classes), plan, depths, folder, i, scores, base)
            for i in range(5)
        ]
        for job in as_completed(jobs):
            ix, prob, report = job.result()
            extended[ix] = prob
            folds.append(report)
    folds.sort(key=lambda d: d["fold"])
    outcome = species.score(y, extended, len(classes))
    limited = [v for f in folds for v in f["refit"]]
    return dict(
        primary=sha256(folder / "scores.json"),
        features=meta["features_sha"],
        n=len(entries),
        folds=folds,
        old=check,
        new=outcome,
        changed=int(np.sum(extended.argmax(1) != base.argmax(1))),
        inner_redone=len(limited),
        inner_capped=sum(r["n"] >= EXTENDED for r in limited),
        outer_redone=sum(f["outer_redone"] for f in folds),
        outer_capped=sum(f["outer_new"] >= EXTENDED for f in folds),
        selection_changes=sum(f["changed"] for f in folds),
    )


def main():
    parser = argparse.ArgumentParser()
    for key in ("features", "roles", "scores", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    require(1 <= args.workers <= min(5, int(os.environ.get("MMB_CPU", os.cpu_count()))), "workers")
    require(sklearn.__version__ == "1.2.2" and species.MAX_ITER == PRIMARY, "reference environment")
    result = args.out / "sensitivity.json"
    require(
        not result.exists() and args.scores.resolve() not in result.resolve().parents,
        "separate output required",
    )
    # This module runs as a standalone process. Keep every solver setting except the cap.
    try:
        species.MAX_ITER = EXTENDED
        with threadpool_limits(limits=1):
            log(
                "sensitivity_start",
                workers=args.workers,
                sklearn=sklearn.__version__,
                pools=threadpool_info(),
                cap=EXTENDED,
            )
            splits = {s: audit(args, s) for s in ("linked", "pcm_f32")}
    finally:
        species.MAX_ITER = PRIMARY
    save(
        result,
        dict(
            cap=EXTENDED,
            primary=PRIMARY,
            splits=splits,
            sklearn=sklearn.__version__,
            model=args.name,
        ),
    )
    log("sensitivity_complete", digest=sha256(result), errors=0)


if __name__ == "__main__":
    main()
