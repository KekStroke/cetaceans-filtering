"""H3 and auxiliary temporal controls. Run only after locking P16/D16.

Read held-out labels in the CPU scorer, retain the original detections and
all rounded timestamps, and keep fixed-threshold and recalibrated trials apart.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .aggregate import SEEDS, TAGS, Samples, f1, verified
from .band_contrasts import MODE, click_roles, describe
from .events import H
from .grids import file_grid
from .io import log, read, reserve, rows, save, sha256, write_rows
from .resolution import FACTORS, Lattice, TOLERANCES, analyze, score, selected
from .uncertainty import finite

BEATS = (87_500_000,160_000_000,15)
STUDENT = (1_296_875,H,1999)
VECTORS = tuple(f"v{n}.{p}" for n in (2,4) for p in range(n))


def outcome(grid,z,radius,cut):
    if z.shape != grid.t.shape or not np.isfinite(z).all():
        raise ValueError("wrong number of scores or nonfinite logits")
    if cut is None:
        return None
    i = selected(grid.t,z,radius,cut)
    return {str(t):score(grid.t[i],grid.ref,t) for t in TOLERANCES}


def checked_logits(path, digest, expected, accept_extra=False):
    with np.load(verified(path,digest),allow_pickle=False) as data:
        if set(expected)-set(data.files) or (not accept_extra and set(data.files)!=set(expected)):
            raise ValueError("missing or extra predictions")
        return {k:data[k] for k in expected}


def controls(root, role, tag, seed, label, truth, grids, radius, threshold, selection, out):
    key = tag+"/"+seed
    table = read(root/"vectors/calibration.json")[tag][seed]
    if set(table) != set(VECTORS) or set(role["vectors"][seed]) != set(VECTORS):
        raise ValueError("incomplete vector phases")
    trials = {}
    for sub in VECTORS:
        info = table[sub]
        if info["selection"] != selection:
            raise ValueError("changed layer or calibration")
        verified(root/"vectors"/sub/key/"calibration.npz",info["raw"])
        proposal = info["tuning"]["f1"]
        fresh = proposal["threshold"] if proposal else None
        z = checked_logits(root/"pred/vectors"/sub/key/(label+".npz"),role["vectors"][seed][sub],truth)
        for k,g in grids.items():
            trials.setdefault(k,{})[sub] = dict(
                original=outcome(g,z[k],radius,threshold),recalibrated=outcome(g,z[k],radius,fresh),
                source_threshold=fresh)
    narrow = read(root/"narrow/infer_complete.json")["outputs"][tag]
    if narrow["roles"]!={"transfer":role["roles"]["transfer"]}:
        raise ValueError("mismatched narrowing controls")
    logits = checked_logits(root/"narrow/raw"/key/(label+".npz"),narrow["raw"][seed][label],truth)
    for k,g in grids.items():
        out[k].update(vectors=trials[k],narrow=outcome(g,logits[k],radius,threshold))


def score_one(job):
    root,dest,tag,num,truth = job
    seed = str(num)
    path = tag+"/"+seed
    proof = read(root/"pred/infer_complete.json")
    selection = proof["trained"][tag]["selection_hashes"][seed]
    pick = read(verified(root/"fit"/path/"selected.json",selection))
    label = "common"+str(pick["selected"])
    lk = pick["heads"][label]
    radius = lk["radius"]
    criterion = lk["tuning"][str(radius)]["f1"]
    if criterion is None or lk["native"]:
        raise ValueError("no frozen common threshold")
    cut = criterion["threshold"]
    assignment = proof["outputs"][tag]
    if set(assignment["roles"]["transfer"]) != set(truth):
        raise ValueError("unexpected test cohort")
    digest = assignment["raw"][seed][label]
    logits = checked_logits(root/"pred/raw"/path/(label+".npz"),digest,truth,True)
    grids, out, raw = {},{},{}
    for k,r in truth.items():
        duration = r["duration_ns"]
        t = np.arange(0,duration,H,dtype=np.int64)
        marks = np.sort(np.asarray(r["toa_ns"],dtype=np.int64))
        g = grids[k] = Lattice(0,duration,t,marks)
        native = file_grid(duration,BEATS,True)[0]
        if not len(native):
            raise ValueError("no actual token centres")
        report,keep = analyze(g,logits[k],radius,cut,native)
        raw.update({k+"_"+part:arr for part,arr in keep.items()})
        out[k] = dict(id=k,group=r["group"],strict=r.get("strict",True),tag=tag,seed=num,
                      duration=duration,reference=len(marks),analysis=report,threshold=cut,
                      radius=radius,depth=pick["selected"])
    del logits
    controls(root,assignment,tag,seed,label,truth,grids,radius,cut,selection,out)
    d = dest/path
    d.mkdir(parents=True,exist_ok=False)
    np.savez(d/"decisions.npz",**raw)
    receipt = dict(decisions=sha256(d/"decisions.npz"),selection=selection,logits=digest,
                   counts=write_rows(d/"counts.jsonl",out.values()))
    save(d/"check.json",receipt)
    return path,sha256(d/"check.json")


def counts(v):
    return (v["tp"],v["fp"],v["fn"])


def paired(records, field, tol, strict, mode=""):
    """Compute comparable differences and retain the full support of every draw."""
    kept = [r for r in records if (not strict or r["strict"]) and
            (field not in r["analysis"] or r["analysis"][field]["included"])]
    if not kept:
        return dict(defined=False,reason="no paired intervals")
    fits = sorted({(r["tag"],r["seed"]) for r in records})
    participants = [set() for _ in fits]
    samples = Samples({"target":{r["group"] for r in kept}})
    index = samples.index["target"]
    raw = np.zeros((len(index),len(fits),2,3),dtype=np.int64)
    for r in kept:
        base = r["analysis"]["round_16"]["scores"][str(tol)]["fine"]
        if field=="narrow":
            changed = r["narrow"][str(tol)]
        elif field in VECTORS:
            alt = r["vectors"][field][mode]
            if alt is None:
                return dict(defined=False,reason="no calibrated threshold")
            changed = alt[str(tol)]
        else:
            changed = r["analysis"][field]["scores"][str(tol)]["rounded"]
            if sum(counts(changed)[:2])!=sum(counts(base)[:2]):
                raise ValueError("lost detections in rerounding")
        if any(v["tp"]+v["fn"]!=r["reference"] for v in [base,changed]):
            raise ValueError("unaligned denominators")
        j = fits.index((r["tag"],r["seed"]))
        key = r["id"],r["group"],r["duration"]
        if key in participants[j]:
            raise ValueError("duplicate prediction")
        participants[j].add(key)
        raw[index[r["group"]],j] += [counts(base),counts(changed)]
    if not all(s==participants[0] for s in participants):
        raise ValueError("unpaired target support")
    values = f1(samples.total("target",raw))
    results = describe(values[:,:,0]-values[:,:,1],samples)
    return dict(defined=True,tolerance_ns=tol,files=len(participants[0]),unit="date" if len(fits)==3 else "WAV",
                groups=len(index),annotations=int(raw[:,0,0,::2].sum()),
                seconds=sum(v[2] for v in participants[0])/1e9,
                original=finite(values[0,:,0].mean()),alternative=finite(values[0,:,1].mean()),
                original_minus_alternative=results)

def geometry(records, label, tol):
    rounding = label.startswith("round_")
    used = [r for r in records if tol==20_000_000 or r["strict"]]
    fits = sorted({(r["tag"],r["seed"]) for r in used})
    details = np.zeros((len(fits),12),np.int64)
    max_error = 0
    for r in used:
        a = r["analysis"][label]
        v = details[fits.index((r["tag"],r["seed"]))]
        v[0] += a["excluded_ns"]
        if not a["included"]:
            continue
        v[1:4] += [1,r["reference"],a["nodes"]]
        s = a["scores"][str(tol)]
        if rounding:
            v[4:7] += counts(s["rounded"])
            v[7] += s["rounded_reach"]
            v[8] += a["collisions"]
        else:
            v[4:7] += counts(s)
            v[7:10] += [s[k] for k in ("independent","unique","separated")]
            v[10] += a.get("sum_abs_error_ns",0)
            max_error=max(max_error,a.get("max_error_ns",0))
        v[11] += r["duration"]
    if np.any(details[:,:4]!=details[:1,:4]):
        raise ValueError("inconsistent masks")
    excluded,files,n,nodes = map(int,details[0,:4])
    if not n:
        return dict(defined=False,excluded_ns=excluded)
    result = dict(defined=True,excluded_ns=excluded,files=files,n=n,nodes=nodes,
                  duration_ns=int(details[0,11]),reach=float(details[:,7].mean()/n),
                  f1=finite(f1(details[:,4:7]).mean()),recall=float(details[:,4].mean()/n))
    if rounding:
        result.update(mean_collisions=float(details[:,8].mean()))
    else:
        result.update(one_to_one=float(details[:,8].mean()/n),decoder_limit=float(details[:,9].mean()/n))
        if label=="nearest_beats":
            result.update(max_error_ns=max_error,mean_error_ns=float(details[:,10].mean()/nodes))
    return result


def summarize(records):
    tables = {}
    rounding = ["round_"+s for s in ("2","4","16","beats")]
    phases = [f"thin_{n}_{i}" for n in FACTORS for i in range(n)]
    for t in TOLERANCES:
        strict = t!=20_000_000
        tables[str(t)] = dict(
            round={k:paired(records,k,t,strict) for k in rounding},
            geometry={k:geometry(records,k,t) for k in rounding+phases+["nearest_beats"]},
            vectors={k:{m:paired(records,k,t,strict,m) for m in ("original","recalibrated")} for k in VECTORS},
            unexpected_narrowing=paired(records,"narrow",t,strict))
    return dict(primary=tables["2500000"]["round"]["round_16"],controls=tables)


def run(roles,root,out,workers):
    if not 1<=workers<=8:
        raise ValueError("workers")
    ref,digest = click_roles(roles)
    complete = read(root/"complete.json")
    fit = read(verified(root/"fit/fit_complete.json",complete["fit"]))
    verified(root/"vectors/calibration.json",complete["calibration"])
    if (fit["scope"]!=MODE or fit["model"]!="P16_D16" or complete["technical"] or
            fit["technical"] or tuple(fit["axis"])!=STUDENT or set(fit["trained"])!=set(TAGS)):
        raise ValueError("production P16/D16 required")
    for name,hz in (("pred",32000),("narrow",8000)):
        pred = read(verified(root/name/"infer_complete.json",complete[name]))
        if (any(pred[k]!=v for k,v in fit.items()) or pred["applied_hz"]!=hz or
                pred["unexpected_narrowing"]!=(name=="narrow")):
            raise ValueError("frozen model changed")
    out.mkdir(exist_ok=True,parents=True)
    reserve(out,2**30)
    jobs = [(root,out,tag,s,ref[tag[0]]) for tag,s in product(TAGS,SEEDS)]
    inputs = {}
    with ProcessPoolExecutor(workers) as pool:
        for path,h in pool.map(score_one,jobs):
            inputs[path]=h
            log("temporal_fit",fit=path)
    result = {}
    for side in ("D","W"):
        files = []
        for path,h in inputs.items():
            if path[0]!=side:
                continue
            receipt = read(verified(out/path/"check.json",h))
            files.extend(rows(verified(out/path/"counts.jsonl",receipt["counts"])))
        result[side]=summarize(files)
        log("direction",side=side,n=len(files))
    save(out/"resolution.json",dict(scope=MODE,roles=digest,inputs=inputs,source=sha256(root/"complete.json"),
                                 seed=2027,draws=10000,conditions=result,primary_supported=False))
    log("resolution_complete",sha=sha256(out/"resolution.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("roles","root","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args()
    run(a.roles,a.root,a.out,a.workers)
