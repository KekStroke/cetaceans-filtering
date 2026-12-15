"""Development diagnostics and held-out tape probes for the digital bandwidth analysis."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .hiceas import verdict
from .io import log, read, rows, save, sha256, write_rows
from .species import fit, nested_fold, score
from .uncertainty import draws, interval

DEPTHS = [4, 8, 12, 16]
CONDITIONS = {
    16000: [(8000, 8000), (16000, 16000), (8000, 16000), (32000, 16000)],
    32000: [(8000, 8000), (16000, 16000), (32000, 32000)],
}


def cohort(roles, master, hz):
    path = master/f"species_{hz}.json"
    pack = read(master/"pack.json")
    if (pack["hashes"][path.name] != sha256(path) or pack["roles"] != sha256(roles/"roles.json")
            or read(roles/"roles.json")["species"] != sha256(roles/"species.jsonl")):
        raise ValueError("unrecognized roles")
    plan = read(path)
    info = {r["id"]:r for r in rows(roles/"species.jsonl")}
    records = [info[k] for k in plan["ids"]]
    classes, y = np.unique([r["label"] for r in records], return_inverse=True)
    tapes = np.array([r["linked"] for r in records])
    if (plan["rate"] != hz or len(set(tapes)) != plan["tapes"] or len(y) != plan["clips"]
            or classes.tolist() != plan["classes"]):
        raise ValueError("unsupported taxonomy or cohort")
    outer = np.asarray(plan["outer"])
    for k, fold in enumerate(plan["inner"]):
        local = np.array(fold["fold"])
        if set(tapes[outer == k]).intersection(tapes[outer != k]):
            raise ValueError("tape across outer boundary")
        for v in range(3):
            if set(tapes[local == v]).intersection(tapes[local != v]):
                raise ValueError("tape across inner boundary")
    return plan, y, tapes


def features(root, inputs, band, hz, ids, interim=False, *, depths=DEPTHS, width=1024):
    r = read(root/"features.json")
    f = root/f"species_{hz}.npz"
    if (r["technical"] or r["interim"] != interim or r["band"] != band or r["layers"] != depths
            or r["update"] != (10000 if interim else 20000)
            or r["inputs"] != sha256(inputs/"pack.json") or sha256(f) != r["species"][str(hz)]["sha256"]):
        raise ValueError("feature receipt mismatch")
    with np.load(f, allow_pickle=False) as d:
        mapping = {k:j for j,k in enumerate(d["id"].tolist())}
        if len(mapping) != len(d["id"]) or (interim and set(mapping) != set(ids)):
            raise ValueError("unknown or duplicate development inputs")
        x = d["features"][[mapping[i] for i in ids]].astype(np.float64)
    if x.shape != (len(ids), len(depths), width) or not np.isfinite(x).all():
        raise ValueError("invalid embedding")
    return x, r["student_sha256"]


def interim(plan, y, x, out, origin):
    """No outer fold zero input. C=1 and last block chosen before this probe."""
    v = np.array(plan["inner"][0]["fold"])
    training, dev = (np.flatnonzero(a) for a in (v > 0, v == 0))
    if len(x) != len(y):
        raise ValueError("incomplete development selection")
    p, _ = fit(x, y, training, dev, 1., len(plan["classes"]))
    result = dict(origin=origin, development_only=True, outer=0, inner=0, C=1., layer="last",
                  n_train=len(training), n_dev=len(dev), **score(y[dev], p, len(plan["classes"])))
    save(out, result)
    log("development", accuracy=result["accuracy"], n=result["n_dev"])


def dev_only(plan):
    keep = np.array(plan["outer"]) != 0
    inner = np.array(plan["inner"][0]["fold"])[keep]
    if min(inner) < 0:
        raise ValueError("outer test inside development cohort")
    return dict(ids=np.asarray(plan["ids"])[keep].tolist(), classes=plan["classes"],
                inner=[dict(fold=inner.tolist())]), keep


def reference(folder, plan):
    r = read(folder/"receipt.json")
    if (r["task"] != "species" or r["index_sha"] != sha256(folder/"index.jsonl")
            or r["features_sha"] != sha256(folder/"features.npy")):
        raise ValueError("invalid comparator")
    ix = {r["id"]:j for j,r in enumerate(rows(folder/"index.jsonl"))}
    return np.load(folder/"features.npy", mmap_mode="r", allow_pickle=False)[
        [ix[k] for k in plan["ids"]], -1].astype(np.float64)


def weighted(correct, groups, weights):
    n = np.bincount(groups)
    hits = np.bincount(groups, weights=np.asarray(correct, dtype=np.int64), minlength=len(n))
    return (weights@hits)/(weights@n)


def contrasts(names, results, tapes, comparisons):
    labels, sample = draws(tapes)
    groups = np.array([labels.index(t) for t in tapes])
    samples = {n:weighted(results[n], groups, sample) for n in names}
    summary = []
    for left, right, diagonal in comparisons:
        d = samples[left]-samples[right]
        bounds = interval(d)
        delta = float(np.mean(results[left])-np.mean(results[right]))
        leave = {str(g):float(np.mean(results[left][tapes != g])-np.mean(results[right][tapes != g]))
                 for g in labels if np.any(tapes != g)}
        summary.append(dict(leave_one_group_out=leave, left=left, right=right, diagonal=diagonal, delta=delta, interval=bounds,
                            digital_margin=verdict(bounds) if diagonal else None,
                            physical_verdict="insufficient_support", reason="unverified sensor chain",
                            tapes=len(labels), clips=len(tapes)))
    return summary, samples


def run_condition(plan, y, tapes, x, destination, source, workers, depths=DEPTHS):
    if x.ndim != 3 or x.shape[:2] != (len(y), len(depths)) or not np.isfinite(x).all():
        raise ValueError("incomplete feature tensor")
    destination.mkdir(parents=True, exist_ok=False)
    classes = len(plan["classes"])
    probs = np.full((len(y), classes), np.nan)
    decisions = []
    start = time.monotonic()

    def execute(k):
        last = time.monotonic()

        def progress(fold, depth, c):
            nonlocal last
            if time.monotonic()-last >= 55:
                last = time.monotonic()
                log("species_progress", condition=destination.name, fold=fold, layer=depth, C=c)

        return nested_fold(k, x, y, classes, plan, depths, progress)

    with ThreadPoolExecutor(workers) as pool:
        for j, (idx, pred, choices, state) in enumerate(pool.map(execute, range(len(plan["inner"])))):
            if choices["fold"] != j or np.isfinite(probs[idx]).any():
                raise ValueError("repeated predictions")
            probs[idx] = pred
            file = destination/f"head-{j}.npz"
            np.savez(file, **state)
            decisions.append(dict(choices, model=sha256(file)))
            save(destination/f"choice-{j}.json", decisions[-1])
            diag = choices["optimization"]
            log("nested_fold", fold=j, condition=destination.name, seconds=time.monotonic()-start,
                capped_inner=len(diag["inner_limit"]), outer_iterations=diag["outer_iter"])
    pred = probs.argmax(1)
    summary = score(y, probs, classes)
    result = write_rows(destination/"predictions.jsonl", (
        dict(id=ident, linked=str(tapes[i]), fold=plan["outer"][i], truth=int(y[i]),
             prediction=int(pred[i]), probability=probs[i].tolist()) for i,ident in enumerate(plan["ids"])))
    save(destination/"evaluation.json", dict(summary, choices=decisions, source=source, cohort=plan["rate"],
                                              predictions=result, classes=plan["classes"],
                                              clips=len(y), tapes=plan["tapes"], descriptive=True))
    return pred == y


def name(pair):
    return "P%d_D%d" % (pair[0]//2000, pair[1]//2000)


def reuse_primary(path, cell, digest, plan, y, tapes, student):
    """Reuse a locked final fit only with identical inputs, roles, weights and predictions."""
    stamp = read(path/"primary.json")
    folder = path/"32000"/cell
    report = folder/"evaluation.json"
    if (stamp["contract"] != digest or stamp["evaluations"][cell] != sha256(report)
            or stamp["pairs"] != sha256(path/"32000/paired.json")):
        raise ValueError("primary analysis changed")
    r = read(report)
    scores = folder/"predictions.jsonl"
    if (r["source"] != student or r["cohort"] != plan["rate"] or r["classes"] != plan["classes"]
            or r["predictions"] != sha256(scores) or len(r["choices"]) != len(plan["inner"])):
        raise ValueError("incompatible primary fit")
    for j,entry in enumerate(r["choices"]):
        if entry["fold"] != j or sha256(folder/f"head-{j}.npz") != entry["model"]:
            raise ValueError("primary head changed")
    data = list(rows(scores))
    if (len(data)!=len(y) or [v["id"] for v in data]!=plan["ids"] or
            [v["fold"] for v in data]!=plan["outer"] or [v["linked"] for v in data]!=list(map(str,tapes))
            or [v["truth"] for v in data]!=y.tolist()):
        raise ValueError("unpaired primary targets")
    probabilities = np.asarray([v["probability"] for v in data])
    if (probabilities.shape != (len(y),len(plan["classes"])) or np.any(probabilities<0)
            or [v["prediction"] for v in data]!=probabilities.argmax(1).tolist()
            or any(r[k]!=value for k,value in score(y,probabilities,len(plan["classes"])).items())):
        raise ValueError("primary predictions do not reproduce")
    return probabilities.argmax(1)==y


def main(opt):
    paths = {b:p for b,p in zip([8000, 16000, 32000], [opt.b8, opt.b16, opt.b32]) if p}
    if opt.interim:
        plan, y, tapes = cohort(opt.roles, opt.inputs, 16000)
        dev, mask = dev_only(plan)
        for band, folder in paths.items():
            x, student = features(folder, opt.inputs, band, 16000, dev["ids"], True)
            interim(dev, y[mask], x[:, -1], opt.out/f"dev_{band}.json", student)
        for folder in opt.reference:
            interim(dev, y[mask], reference(folder, dev), opt.out/f"dev_{folder.name}.json",
                    dict(comparator=folder.name, scope="supplied audio on matched development IDs"))
        return
    required = {16000,32000} if opt.primary_only else {8000,16000,32000}
    if set(paths) != required or opt.reference:
        raise ValueError("incorrect frozen model set")
    contract = dict(cohort=sha256(opt.inputs/"species_32000.json"),roles=sha256(opt.roles/"roles.json"),
                    code={f:sha256(Path(__file__).with_name(f)) for f in ("band_species.py","species.py")},
                    features={str(p):sha256(paths[p]/"features.json") for p in (16000,32000)})
    for hz, evaluations in CONDITIONS.items():
        if opt.primary_only and hz != 32000:
            continue
        plan, y, tapes = cohort(opt.roles, opt.inputs, hz)
        results = {}
        dst = opt.out/str(hz)
        for p, d in evaluations:
            if opt.primary_only and p == 8000:
                continue
            x, origin = features(paths[p], opt.inputs, p, d, plan["ids"])
            tag = name((p, d))
            if opt.reuse_primary and hz == 32000 and p != 8000:
                results[tag] = reuse_primary(opt.reuse_primary,tag,contract,plan,y,tapes,origin)
                log("reused_primary",condition=tag)
            else:
                results[tag] = run_condition(plan, y, tapes, x, dst/tag, origin, opt.workers)
        pairs = ([("P4_D4", "P8_D8", True), ("P4_D8", "P8_D8", False),
                  ("P4_D8", "P16_D8", False), ("P8_D8", "P16_D8", False)]
                 if hz == 16000 else [("P8_D8", "P16_D16", True), ("P4_D4", "P16_D16", True)])
        if opt.primary_only:
            pairs = pairs[:1]
        summary, sample = contrasts(sorted(results), results, tapes, pairs)
        if opt.reuse_primary and hz==32000:
            earlier = read(opt.reuse_primary/"32000/paired.json")["comparisons"]
            if earlier!=summary[:1]:
                raise ValueError("primary contrast did not reproduce")
            save(dst/"reused.json",dict(primary=str(opt.reuse_primary),sha=sha256(opt.reuse_primary/"primary.json")))
        np.savez(dst/"bootstrap.npz", **sample)
        save(dst/"paired.json", dict(comparisons=summary, bootstrap=sha256(dst/"bootstrap.npz")))
        if opt.primary_only:
            save(opt.out/"primary.json",dict(contract=contract,pairs=sha256(dst/"paired.json"),
                 evaluations={k:sha256(dst/k/"evaluation.json") for k in results}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roles", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    for band in ("b8", "b16", "b32"):
        p.add_argument("--"+band, type=Path)
    p.add_argument("--reference", type=Path, nargs="*", default=[])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--interim", action="store_true")
    mode.add_argument("--primary-only", action="store_true", help="Final predeclared 16/32 kHz comparison")
    mode.add_argument("--reuse-primary", type=Path, help="Verified output from --primary-only")
    p.add_argument("--workers", type=int, default=2)
    with threadpool_limits(limits=1):
        main(p.parse_args())
