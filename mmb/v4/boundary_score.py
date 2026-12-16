"""Source-only calibration followed by scoring of frozen boundary predictions."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mmb.click_metrics import evaluate_file, night_table, role_tables
from mmb.clickdata import routes, source_split
from mmb.energy import AXIS, TAGS, apply, fit
from mmb.features import Inputs
from mmb.io import log, read, rows, save, sha256, write_rows


def check(folder, meta, tag, seed, kind, records, design):
    split = source_split(records, tag[0], int(tag[1:]))
    if (
        meta["tag"] != tag
        or meta["seed"] != seed
        or meta["split"] != split
        or split != design["split"][tag]
    ):
        raise ValueError("split mismatch")
    if meta["epoch"] != (0 if kind == "random" else design["plan"]["epochs"]):
        raise ValueError("training length")
    parents = design["parents"]
    seen = set()
    for ids in split.values():
        group = {parents[k] for k in ids}
        if group & seen:
            raise ValueError("parent collision")
        seen |= group
    if sha256(folder / "distance.npz") != meta["sha256"]:
        raise IOError("changed predictions")
    return split


def run(args):
    base, src, out, seed, kind = args
    t = time.monotonic()
    audio = Inputs(base / "v3_audio")
    records, labels = routes(base / "v3_route", audio)
    out = out / (kind + "-" + str(seed))
    design = read(src / "design.json")
    locks = {}
    digests = read(src / f"seed-{seed}.json")
    for tag in TAGS:
        folder = src / f"{tag}-{seed}" / kind
        if (kind == "nce" or design["plan"].get("control_only")) and sha256(
            folder / "locked.json"
        ) != digests[f"{tag}-{seed}"]:
            raise ValueError("changed inference lock")
        meta = read(folder / "locked.json")
        split = check(folder, meta, tag, seed, kind, records, design)
        seen = split["train"] + split["dev"] + split["calibration"]
        with np.load(folder / "distance.npz", allow_pickle=False) as values:
            if set(values.files) != set().union(*split.values()):
                raise ValueError("missing audio")
            opt = fit({k: values[k] for k in seen}, split, {k: labels[k] for k in seen})
        locks[tag] = dict(
            opt, seen=seen, source=sha256(folder / "locked.json"), input=meta["sha256"]
        )
    save(out / "locks.json", locks)
    log("thresholds_locked", model=kind, seed=seed, seconds=time.monotonic() - t, heads=len(locks))
    # The first access to target annotations is after all 11 threshold locks.
    path = Path(os.environ.get("MMB_ROLES", base / "v3_roles"))
    assert sha256(path / "clicks.jsonl") == read(path / "roles.json")["clicks"]
    truth = {r["id"]: r for r in rows(path / "clicks.jsonl")}
    assert set(truth) == {r["id"] for r in records}
    locks = read(out / "locks.json")
    scores, night, pooled, per_file = [], [], [], []
    tick = time.monotonic()
    for tag in TAGS:
        folder = src / f"{tag}-{seed}" / kind
        split = source_split(records, tag[0], int(tag[1:]))
        opt = locks[tag]
        info = dict(model=kind, hz=32000, source=tag[0], rotation=int(tag[1:]), seed=seed)
        if sha256(folder / "distance.npz") != opt["input"]:
            raise IOError("modified scores")
        with np.load(folder / "distance.npz", allow_pickle=False) as values:
            for role in ("test", "transfer", "night"):
                if set(split[role]) & set(opt["seen"]):
                    raise ValueError("test leakage")
                items = []
                for ident in split[role]:
                    r = truth[ident]
                    v, _ = evaluate_file(r, AXIS, opt, apply(values[ident], opt))
                    items.append((r, v))
                    entry = dict(id=ident, role=role, tag=tag)
                    if role == "night":
                        entry.update(v["main"])
                    else:
                        entry["count"] = {str(tol): a["count"] for tol, a in v["main"].items()}
                    per_file.append(entry)
                if role == "night":
                    night.extend(night_table(items, info))
                elif role == "test" and tag[0] == "W":
                    pooled.extend(items)
                else:
                    scores.extend(role_tables(items, dict(info, role=role)))
                if time.monotonic() - tick > 55:
                    log("boundary_scoring", kind=kind, seed=seed, tag=tag, role=role)
                    tick = time.monotonic()
    scores.extend(
        role_tables(
            pooled, dict(model=kind, hz=32000, source="W", role="test", rotation=None, seed=seed)
        )
    )
    if len(scores) != 160 or len(night) != 22:
        raise ValueError("coverage")
    receipts = dict(
        scores=write_rows(out / "scores.jsonl", scores),
        night=write_rows(out / "night.jsonl", night),
        files=write_rows(out / "files.jsonl", per_file),
        locks=sha256(out / "locks.json"),
        seed=seed,
        model=kind,
        protocol="provider_labels_as_complete",
    )
    save(out / "checked.json", receipts)
    log(
        "boundary_checked",
        model=kind,
        seed=seed,
        n=len(scores),
        seconds=time.monotonic() - t,
        errors=0,
    )
    return receipts


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("predictions")
    p.add_argument("--seeds", nargs="+", type=int, default=[5, 11, 23])
    p.add_argument("--random", action="store_true")
    p.add_argument("--control-only", action="store_true")
    a = p.parse_args()
    base = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
    src = base / a.predictions
    out = Path(os.environ["MMB_OUT"])
    jobs = [(base, src, out, i, "nce") for i in a.seeds]
    if a.control_only:
        if a.random or not read(src / "design.json")["plan"].get("control_only"):
            p.error("control-only requires a matching manifest")
        jobs = [(base, src, out, i, "random") for i in a.seeds]
    elif a.random:
        jobs.append((base, src, out, 5, "random"))
    log("boundary_scores_start", n=len(jobs), source=a.predictions)
    with ProcessPoolExecutor(min(len(jobs), int(os.environ["MMB_CPU"]))) as pool:
        results = list(pool.map(run, jobs))
    save(out / "verified.json", results)
