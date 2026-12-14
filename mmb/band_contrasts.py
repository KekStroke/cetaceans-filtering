"""Support-matched bandwidth contrasts from retained per-recording predictions.

Sample complete recording days (or the original target WAV when there is no
encounter ID). Fit repetitions share the very same draws. Neither the number of
seeds nor the number of source rotations increases the target sample size.
"""
from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .aggregate import K21, MAIN, SEEDS, TAGS, Samples, f1, field, keyed, verified
from .hiceas import verdict
from .io import log, read, rows, save, sha256
from .uncertainty import finite, interval

BANDS = (4, 8, 16)
PAIRS = ((8, 16), (4, 16), (4, 8))
MODE = "exploratory_full_file_negatives"


def name(p, d):
    return f"P{p}_D{d}"


def describe(v, samples):
    """One row per observation, omitted group, or draw. Columns are repeated fits."""
    if v.ndim != 2 or v.shape[0] != samples.n or v.shape[1] not in (3, 30):
        raise ValueError("unexpected sample/fit matrix")
    mean = v.mean(1)
    individual = v[0].reshape(-1, len(SEEDS))
    return dict(value=finite(mean[0]), interval=interval(mean[samples.boot:]),
                by_seed={str(s):finite(a) for s,a in zip(SEEDS,individual.mean(0))},
                by_rotation=[list(map(finite,z)) for z in individual],
                leave_one_out={g:finite(mean[i]) for i,(_,g) in enumerate(samples.omit,1)})


def contrast(left, right, samples, kind, a, b, supported=True):
    if left.shape != right.shape:
        raise ValueError("unpaired fit matrices")
    r = describe(left-right, samples)
    decision = verdict(r["interval"], supported) if kind == "diagonal" else None
    return dict(r, left=a, right=b, comparison=kind, digital_margin=decision,
                physical_verdict="insufficient_support")


def comparisons(values, samples, task, supported=True):
    """Primary pairs appear before auxiliary comparisons. P/D in acoustic kHz."""
    plan = []
    if task == "click":
        plan.append(("H1",name(16,4),name(4,4)))
    if task == "mel":
        plan.extend(("diagonal","logmel_"+str(p*2000),"logmel_"+str(q*2000)) for p,q in PAIRS)
    else:
        plan.extend(("diagonal", name(p,p),name(q,q)) for p,q in PAIRS)
        plan.extend(("fixed_D8",name(p,8),name(q,8)) for p,q in combinations(BANDS,2))
    return [contrast(values[a],values[b],samples,k,a,b,supported) for k,a,b in plan]


def click_roles(roles):
    digest = read(roles/"roles.json")["clicks"]
    data = list(rows(verified(roles/"clicks.jsonl",digest)))
    if len({r["id"] for r in data}) != len(data) or any(r["full_coverage_verified"] for r in data):
        raise ValueError("requires point-only annotations")
    # The key denotes the SOURCE. Ref data always belong to the other archive.
    ref = dict(D={r["id"]:r for r in data if r["archive"]=="W"},
               W={r["id"]:r for r in data if r["archive"]=="D" and r["role"]=="test"})
    for side,n,g,total in (("D",38,11,1738),("W",8,8,5766)):
        group = ref[side]
        if (len(group)!=n or len({r["group"] for r in group.values()})!=g or
                sum(len(r["toa_ns"]) for r in group.values())!=total):
            raise ValueError("changed target support")
    return ref,digest


def click_fit(expected, samples, side, trained, source, lock, root, scores):
    tags = TAGS[:1] if side == "D" else TAGS[1:]
    wanted = "W38" if side == "D" else "D8"
    fits = list(product(tags, SEEDS))
    data = [r for r in scores if r["role"]=="transfer" and r["source"]==side and
            r["nms"]=="main" and r["cohort"]==wanted and r["tol"]==MAIN]
    lookup = {(side+str(r["rotation"]),r["seed"]):r for r in data}
    if len(data) != len(fits) or set(lookup) != set(fits):
        raise ValueError("incomplete transfer scores")
    index = samples.index[side]
    counts = np.zeros((len(index),len(fits),3),dtype=np.int64)
    details = []
    for j,(tag,seed) in enumerate(fits):
        selection = trained["trained"][tag]["selection_hashes"][str(seed)]
        picked = read(verified(source/tag/str(seed)/"selected.json", selection))
        n = "common"+str(picked["selected"])
        key = f"{tag}/{seed}/{n}"
        p = root/"contributions"/key
        record = read(verified(p/"counts.json",lock["heads"][key]))
        if (record["lock"] != picked["heads"][n] or record["model"] != lock["model"] or
                record["seed"] != seed or record["tag"] != tag or record["lock"]["native"]):
            raise ValueError("incompatible detector contributions")
        files = verified(p/"files.jsonl",record["contributions"])
        target = keyed((r for r in rows(files) if r["role"]=="transfer"),expected)
        for k,row in target.items():
            item = row["results"]["main"][str(MAIN)]
            count = item["count"]
            if (row["group"] != expected[k]["group"] or row["duration_ns"] != expected[k]["duration_ns"]
                    or not count or count[0]+count[2] != len(expected[k]["toa_ns"])):
                raise ValueError("changed targets or missing threshold")
            counts[index[row["group"]],j] += count[:3]
        r = lookup[tag,seed]
        if r["files"] != len(expected) or r["sensitivity_ap"] is None or not r["counts"]:
            raise ValueError("missing matched score")
        details.append(dict(seed=seed, rotation=tag, depth=picked["selected"], gate=trained["trained"][tag]["gate"],
                            f1=r["counts"]["f1"], ap=r["sensitivity_ap"], recall=r["known_point_recall"]))
    v = f1(samples.total(side, counts))
    if not np.allclose(v[0], [d["f1"] for d in details], atol=1e-12, rtol=0):
        raise ValueError("failed to reconstruct F1")
    return v,dict(f1=describe(v,samples),ap=float(np.mean([d["ap"] for d in details])),
                  recall=float(np.mean([d["recall"] for d in details])),fits=details,
                  primary_f1=None,primary_ap=None)

def student(students, key, trained):
    p,d = trained["pre"], trained["rate"]
    digest = trained["student"]
    if (key != name(p//2000,d//2000) or p not in (8000,16000,32000) or d not in (8000,16000,32000) or
            len(bytes.fromhex(digest)) != 32 or students.setdefault(p,digest) != digest):
        raise ValueError("student changed within a row")


def clicks(cfg,roles,task):
    ref,digest = click_roles(roles)
    wanted = ({name(p,d) for p,d in product(BANDS,repeat=2)} if task=="click"
              else {"logmel_"+str(p*2000) for p in BANDS})
    if set(cfg) != wanted:
        raise ValueError("incomplete matrix")
    report, samples, arrays = {},{},{}
    for side,items in ref.items():
        groups = {r["group"] for r in items.values()}
        report[side] = dict(files=len(items),annotations=sum(len(r["toa_ns"]) for r in items.values()),
                            groups=len(groups),unit="date" if side=="D" else "conditional_WAV",cells={})
        samples[side] = Samples({side:groups})
        arrays[side] = {}
    inputs,students = {},{}
    for key,meta in sorted(cfg.items()):
        log("cell",model=key)
        root,source = Path(meta["score"]), Path(meta["fit"])
        lock = read(root/"scored.json")
        fit = read(verified(source/"fit_complete.json",lock["source"]))
        if (fit["model"] != key or lock["model"] != key or lock["roles"] != digest or lock["scope"] != MODE or
                fit["scope"] != MODE or fit.get("technical") or set(fit["trained"]) != set(TAGS)):
            raise ValueError("incorrect inputs or technical run")
        if task=="click":
            student(students,key,fit)
        for attr in (("index","source","route") if task=="click" else ("pack","sources","route")):
            if inputs.setdefault(attr,fit[attr]) != fit[attr]:
                raise ValueError("changed train/dev/calibration inputs")
        scores = list(rows(verified(root/"scores.jsonl",lock["scores"])))
        if len(scores)!=480 or len(lock["heads"])!=33 or any(
                r["primary_ap"] is not None or r["primary_f1"] is not None or r["head"]!="common"
                or r["layer"]!="selected" or r["model"] != key for r in scores):
            raise ValueError("incompatible click scores")
        for side in ref:
            v,summary = click_fit(ref[side],samples[side],side,fit,source,lock,root,scores)
            arrays[side][key] = v
            report[side]["cells"][key] = dict(summary, receipt=sha256(root/"scored.json"))
    for side in ref:
        report[side]["contrasts"] = comparisons(arrays[side],samples[side],task)
    return dict(conditions=report,roles=digest,inputs=inputs,students=students,tolerance_ns=MAIN,
                estimand="sensitivity_only_full_file_negatives",primary_supported=False)


def transfer(cfg,roles):
    expected = {name(p,d) for p in BANDS for d in (p,8)}
    if set(cfg)!=expected:
        raise ValueError("incomplete paired conditions")
    ref = read(roles/"roles.json")
    from .owner import owner
    truth = {r["id"]:r for r in rows(verified(roles/"field.jsonl",ref["field"]))}
    groups = {r["group"] for r in truth.values()}
    if len(groups)!=owner()["days"] or len(truth)!=owner()["files"]:
        raise ValueError("different field cohort")
    samples = Samples({"A":groups})
    students,schedules,keys,report = {},{},{},{}
    data = {t:{} for t in ("O","K","K10")}
    for key,meta in sorted(cfg.items()):
        root,source = Path(meta["score"]),Path(meta["transfer"])
        receipt = read(source/"transfer.json")[key]
        student(students,key,receipt)
        pred = verified(source/key/"field/predicted.json",receipt["field"])
        plan = read(verified(source/key/"source/trained.json",receipt["source"]))
        scores = field(root,key,truth,samples,by_seed=True)
        check = read(root/"internal_A.json")[key]
        report[key] = dict(time_ap=float(np.mean(scores["AP"])),predictions=sha256(pred))
        for s in SEEDS:
            path = source/key/"source"/str(s)/"lock.json"
            schedule = read(verified(path,plan["heads"][str(s)]))["plan_sha"]
            if schedules.setdefault(s,schedule) != schedule:
                raise ValueError("different schedule across conditions")
            table = root/key/"A"/str(s)/"types.jsonl"
            pairs = {(r["id"],tuple(r["indices"]),r["label"]) for r in rows(table)}
            if keys.setdefault("truth",pairs)!=pairs:
                raise ValueError("different reference prompts")
        for t in data:
            data[t][key] = scores[t]
            report[key][t] = describe(scores[t],samples)
            if t in check and not np.isclose(check[t],report[key][t]["value"],rtol=0,atol=1e-12):
                raise ValueError("score mismatch")
        days = scores["days_per_class"]
        if keys.setdefault("support",days) != days:
            raise ValueError("changed support")
    support = dict(K=min(days)>=2,K10=min(days[:K21]+days[K21+1:])>=2,O=len(groups)>=2)
    results = {k:comparisons(v,samples,"field",supported=support[k]) for k,v in data.items()}
    return dict(cells=report,contrasts=results,days_per_class=days,students=students,mode="A",
                support=support,files=len(truth),groups=len(groups),roles=ref["field"],unit="day")


def run(roles, index, out, task):
    cfg = read(index)
    result = transfer(cfg,roles) if task=="field" else clicks(cfg,roles,task)
    save(out/"contrasts.json",dict(result,task=task,internal_only=True,config=sha256(index),
                                   random_state=2027,replicates=10000,margin=.02,seeds=SEEDS,
                                   band_unit="acoustic_kHz",uncertainty="conditional_on_weights"))
    log("complete", task=task, sha256=sha256(out/"contrasts.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task",choices=("click","mel","field"))
    for k in ("roles","index","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.roles,a.index,a.out,a.task)
