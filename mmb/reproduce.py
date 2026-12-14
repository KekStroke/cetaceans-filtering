"""Rebuild the five components directly from saved predictions and role files.

Run only on authorized storage. No model or PCM files are opened. The
raw detector logits and per-bin probabilities stay within the owner site.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from . import aggregate, click_metrics, field_metrics, species
from .io import log, read, reserve, rows, save, sha256


def location(root, value):
    p = Path(value)
    if p.is_absolute() or not (root/p).resolve().is_relative_to(root):
        raise ValueError("paths must be relative to the authorized collection")
    return root/p


def verify_species(path, roles, roster):
    hashes = {}
    for model in roster:
        hashes[model] = {}
        for group in ("linked","pcm_f32"):
            d = path/model/group
            proof = read(d/"scores.json")
            if proof["model"] != model or proof["reference"] or proof["grouping"] != group:
                raise ValueError("invalid species entry")
            labels = proof["classes"]
            if len(labels)!=29 or labels != sorted(set(labels)):
                raise ValueError("invalid label support")
            f = d/"predictions.jsonl"
            split = roles/("species_"+group+".json")
            if (sha256(f)!=proof["hashes"]["predictions"] or sha256(split)!=proof["hashes"]["splits"]):
                raise ValueError("changed species files")
            records = list(rows(f))
            plan = read(split)
            if [r["id"] for r in records]!=plan["ids"] or [r["fold"] for r in records]!=plan["outer"]:
                raise ValueError("species predictions do not cover the outer test roles")
            p = np.asarray([r["p"] for r in records],dtype=float)
            y = np.array([labels.index(r["label"]) for r in records])
            if (p.shape!=(1579,29) or (p<0).any() or (p>1).any() or
                    np.asarray(labels)[p.argmax(1)].tolist() != [r["predicted"] for r in records]):
                raise ValueError("species decisions differ from probabilities")
            scores = species.score(y,p,len(labels))
            if scores != proof["scores"]:
                raise ValueError("species metrics do not reproduce")
            hashes[model][group] = dict(prediction=sha256(f),split=sha256(split))
    return hashes


def rebuild(roles, source, destination, name):
    with threadpool_limits(limits=1):
        fitting,pred = source
        dest = destination/name
        click_metrics.run(roles,fitting,pred,dest)
        return name,dict(score=str(dest),fit=str(fitting)),dict(
            inference=sha256(pred/"infer_complete.json"),training=sha256(fitting/"fit_complete.json"),
            scores=sha256(dest/"scores.jsonl"))


def run(a):
    root = a.root.resolve(strict=True)
    cfg = read(a.index)
    start = time.monotonic()
    if cfg["scope"] != "internal_full_file_sensitivity" or not 1 <= a.workers <= 8:
        raise ValueError("unsupported release or number of workers")
    spec = location(root,cfg["support"]["path"])
    os.environ.update(MMB_FIELD_SPEC=str(spec),MMB_FIELD_SHA=cfg["support"]["sha256"])
    role = location(root,cfg["roles"])
    if sha256(role/"roles.json") != cfg["role_sha256"]:
        raise ValueError("role receipt mismatch")
    roster = aggregate.role_data(role)[0]
    if set(roster) != set(cfg["clicks"]):
        raise ValueError("roster mismatch")
    s = location(root,cfg["species"])
    f = location(root,cfg["field_predictions"])
    sources = {n:tuple(location(root,v[k]) for k in ("fit","infer")) for n,v in cfg["clicks"].items()}
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"internal.json").exists():
        raise FileExistsError("use a clean output directory")
    proof = dict(index=sha256(a.index),roles=sha256(role/"roles.json"),field=sha256(f/"transfer.json"),
                 species=verify_species(s,role,roster),clicks={},numpy=np.__version__,sklearn=sklearn.__version__,
                 python=platform.python_version(),workers=a.workers)
    log("verified_species",models=len(roster))
    with tempfile.TemporaryDirectory(dir=a.scratch) as scratch:
        local = Path(scratch).resolve()
        reserve(local,4*2**30)
        field_metrics.run(role,f,local/"field","A")
        control = dict(scope=cfg["scope"],roles=str(role),species=str(s),field=str(local/"field"),clicks={})
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [pool.submit(rebuild,role,sources[n],local,n) for n in roster]
            for j in jobs:
                name,config,inputs = j.result()
                control["clicks"][name] = config
                proof["clicks"][name] = inputs
                log("recomputed",model=name,seconds=time.monotonic()-start)
        with threadpool_limits(limits=1):
            aggregate.report(control,a.out)
    check = read(a.out/"internal.json")
    if (not check["internal_only"] or check["primary_ranking"] is not None or check["models"] != roster
            or check["comparisons"]["base"]["pairs"] != len(roster)*(len(roster)-1)//2):
        raise ValueError("invalid result")
    proof.update(output=sha256(a.out/"internal.json"),seconds=time.monotonic()-start)
    if cfg.get("expected"):
        # Compare only after computing all products, never consume previous predictions as scores.
        if proof["output"] != cfg["expected"]:
            raise ValueError("products differ from the reference. Review the output hashes.")
    save(a.out/"reconstructed.json",proof)
    log("verified",seconds=proof["seconds"],digest=proof["output"])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for k in ("root","index","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--scratch",type=Path)
    p.add_argument("--workers",type=int,default=2)
    run(p.parse_args())
