"""Recompute source-only detection gates from immutable public feature runs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from .events import TOLERANCES, calibrate, ceilings, logit_threshold, match_detail, peaks, radius
from .grids import file_grid
from .io import log, read, rows, save, sha256


def measure(root, mask, axis, subset, roles, head, lock):
    name = "calibration" if mask else "dev"
    path = root/head/(name+".npz")
    if sha256(path) != lock[name+"_sha"]:
        raise ValueError("logits changed")
    with np.load(path, allow_pickle=False) as zs:
        if set(zs.files) != set(roles[name]):
            raise ValueError("unknown source coverage")
        raw = {k: zs[k] for k in roles[name]}
    result = []
    for k, z in raw.items():
        r = subset[k]
        t = file_grid(r["duration_ns"], axis, lock["native"])[0]
        if len(t) != len(z) or not np.isfinite(z).all():
            raise ValueError("alignment or scores")
        result.append((t, z, r["toa_ns"]))
    return result


def decoded(raw, r):
    for t, z, labels in raw:
        ix = peaks(t, z, r)
        yield t[ix], z[ix], labels


def audit(folder, subset):
    fit = read(folder/"fit_complete.json")
    if set(fit["trained"]) != {"D0", *(f"W{n}" for n in range(10))}:
        raise ValueError("rotation coverage")
    axis = tuple(fit["axis"])
    out = {}
    last = time.monotonic()
    for tag, done in fit["trained"].items():
        path = folder/tag
        block = read(path/"roles.json")
        roles = block["split"]
        source = tag[0]
        rotation = int(tag[1:])
        for key, ids in roles.items():
            want = {k for k, v in subset.items() if v["archive"] == source and
                    (v["role"] if source == "D" else v["roles"][rotation]) == key}
            if set(ids) != want:
                raise ValueError("unexpected training membership")
        r = radius(subset[k]["toa_ns"] for k in roles["dev"])
        if block["radius"] != r:
            raise ValueError("NMS radius")
        upper = []
        for native in (False, True):
            grids = {k: file_grid(subset[k]["duration_ns"], axis, native)[0] for k in roles["dev"]}
            upper.append({str(tol): np.sum([ceilings(grids[k], subset[k]["toa_ns"], tol, r)
                         for k in roles["dev"]], axis=0).tolist() for tol in TOLERANCES})
        if upper != block["ceilings"]:
            raise ValueError("source ceiling mismatch")
        details = []
        for sd in (5, 11, 23):
            current = path/str(sd)
            f = current/"selected.json"
            if done["selection_hashes"][str(sd)] != sha256(f):
                raise ValueError("selection changed")
            pick = read(f)
            head = "common"+str(pick["selected"])
            lock = pick["heads"][head]
            cal = measure(current, True, axis, subset, roles, head, lock)
            dev = measure(current, False, axis, subset, roles, head, lock)
            if any(calibrate(decoded(cal, value)) != lock["tuning"][str(value)] for value in {0, r}):
                raise ValueError("recalibration differs")
            p = lock["tuning"][str(r)]["p50"]
            bound = upper[0]["20000000"][2]
            gate = None
            if p is not None and bound:
                limit = logit_threshold(p["threshold"])
                tp, fp, fn, dup = map(int, np.sum(
                    [match_detail(t[z.astype(np.float64) >= limit], gt, 20_000_000)
                     for t, z, gt in decoded(dev, r)], axis=0))
                pr = tp/(tp+fp) if tp+fp else None
                gate = dict(tp=tp, fp=fp, fn=fn, dup=dup, precision=pr, fraction=tp/bound,
                            passed=pr is not None and pr >= .5 and tp/bound >= .8)
            if gate != lock["gate"]:
                raise ValueError("development result differs")
            details.append(dict(seed=sd, depth_index=pick["selected"], gate=gate, point=p))
            if time.monotonic()-last >= 55:
                log("dev_audit", model=folder.name, tag=tag, seed=sd)
                last = time.monotonic()
        gates = [d["gate"] for d in details]
        status = ("incomplete" if any(i is None for i in gates) else
                  "pass" if sum(d["passed"] for d in gates) >= 2 else "below_target")
        if status != done["gate"]:
            raise ValueError("wrong gate")
        out[tag] = dict(status=status, radius=r, ceilings=upper, seeds=details)
    log("verified_dev", model=folder.name, statuses=Counter(v["status"] for v in out.values()))
    return dict(fit=sha256(folder/"fit_complete.json"), checks=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("roles", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    args = ap.parse_args()
    manifest = args.roles/"clicks.jsonl"
    if sha256(manifest) != read(args.roles/"roles.json")["clicks"]:
        raise ValueError("source manifest changed")
    subset = {r["id"]: r for r in rows(manifest) if
              r.get("role") in ("train", "dev", "calibration") or r.get("strict", False)}
    for folder in args.runs:
        save(args.out/(folder.name+".json"), audit(folder, subset))
