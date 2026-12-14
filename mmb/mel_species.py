"""Nested species probes for the fixed control on both digital cohorts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .band_species import cohort, contrasts, run_condition
from .controlled import Reader
from .io import log, save, sha256
from .logmel import pool


def run(a):
    reader = Reader(a.inputs)
    protocol = dict(transform=sha256(Path(__file__).with_name("logmel.py")),
                    master=sha256(a.inputs/"pack.json"), cohorts={})
    plans = {hz:cohort(a.roles,a.inputs,hz) for hz in (16000,32000)}
    last = time.monotonic()
    cached = {}
    for hz in (8000,16000,32000):
        ids = sorted({i for k,(p,*_) in plans.items() if k >= hz for i in p["ids"]})
        with ThreadPoolExecutor(a.workers) as executor:
            def compute(k):
                return pool(reader.signal(k,hz))

            values = []
            for item in executor.map(compute, ids):
                values.append(item)
                if time.monotonic()-last > 55:
                    last = time.monotonic()
                    log("mel_species", hz=hz, n=len(values), total=len(ids))
        x, lens, counts, fallback = map(np.array,zip(*values))
        if not np.isfinite(x).all() or x.shape != (len(ids),64):
            raise ValueError("invalid mel features")
        path = a.out/f"features_{hz}.npz"
        np.savez(path,id=ids,features=x,valid=counts,real=lens,fallback=fallback)
        cached[hz] = (dict(zip(ids,x)),sha256(path))
        log("features",hz=hz,n=len(ids),fallback=int(fallback.sum()))
    for limit,(plan,y,tapes) in plans.items():
        results = {}
        for hz,(lookup,digest) in cached.items():
            if hz > limit:
                continue
            name = "D"+str(hz//2000)
            x = np.stack([lookup[i] for i in plan["ids"]])[:,None,:]
            p = a.out/str(limit)/name
            origin = dict(features=digest, hz=hz, model="logmel", plan=sha256(a.inputs/f"species_{limit}.json"))
            results[name] = run_condition(plan,y,tapes,x,p,origin,a.workers,depths=[0])
        pairs = ([("D4","D8",True)] if limit == 16000 else
                 [("D4","D16",True),("D8","D16",True)])
        rows, boot = contrasts(sorted(results),results,tapes,pairs)
        np.savez(a.out/str(limit)/"paired.npz", **boot)
        protocol["cohorts"][str(limit)] = dict(comparisons=rows, bootstrap=sha256(a.out/str(limit)/"paired.npz"),
            fits={name:sha256(a.out/str(limit)/name/"evaluation.json") for name in results})
    save(a.out/"mel.json",protocol)
    log("mel_done", digest=sha256(a.out/"mel.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("roles","inputs","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=2)
    with threadpool_limits(limits=1):
        run(p.parse_args())
