"""Prefetch only queue prefixes. Rejections must have a reproducible FIR overflow sample."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from .choose import blocks, validation_days
from .collection import plan, stem
from .io import log, read, rows, save, sha256, write_rows
from .prefix_check import partial


def screen(s, root, out, options):
    name = stem(s)
    src = root/"provisional"/name
    bad = read(src/"excluded.json") if (src/"excluded.json").is_file() else {}
    actual = read(src/"lengths.json") if (src/"lengths.json").is_file() else {}
    protected = validation_days([s], root)
    queues = blocks(s, root, protected, "train", {}, {})
    digest = sha256(root/"inventory"/(name+".jsonl.gz"))
    previous = {}
    for folder in options.previous:
        proof = read(folder/"proof.json")
        if proof["inventory"] != digest or proof["table"] != sha256(folder/"screen.jsonl"):
            raise ValueError("unrecognized prefix receipts")
        previous.update({r["id"]: r for r in rows(folder/"screen.jsonl")})
    retained = []
    if bool(options.resume) != bool(options.resume_sha):
        raise ValueError("a checkpoint and its digest are required together")
    if options.resume:
        if sha256(options.resume) != options.resume_sha:
            raise ValueError("different screening checkpoint")
        valid = {(d, q, entry[1]) for (d,q),values in queues.items()
                 if options.start <= d < options.stop for entry in values}
        retained = list(rows(options.resume))
        if not retained or sha256(options.resume) != options.resume_sha:
            raise ValueError("empty or actively changing screening checkpoint")
        for r in retained:
            if ((r["day"],r["quarter"],r["id"]) not in valid or
                    (r["failure"] and (r["error"] or not r["failure"].startswith("prefix overload: sample=")
                                       or r["id"] in actual))):
                raise ValueError("incompatible prefix evidence")
            previous[r["id"]] = r
        log("resuming", entries=len(retained), checkpoint=options.resume_sha)
    selected = None
    if options.open_slots:
        selected = {(d,q):int(missing) for d,q,n,gone,done,missing in read(options.open_slots)
                    if missing and gone >= options.minimum_rejected}
    need = {}
    for (d, q), values in sorted(queues.items()):
        if not options.start <= d < options.stop:
            continue
        if selected is not None and (d,q) not in selected:
            continue
        order = sorted(values, key=lambda r: r[:3])[options.skip:]
        # An open-slot table already subtracts accepted parents.
        known = sum((selected is None and p in actual) or
                    (p in previous and p not in actual and not previous[p]["failure"])
                    for _, p, *_ in order)
        target = options.good if selected is None else selected[d,q]
        if known >= target:
            continue
        remaining = [(p, r) for _, p, _, _, r in order if p not in previous and p not in actual and p not in bad]
        need[d, q] = dict(left=target-known, n=0, candidates=deque(remaining[options.leave_front:]))

    def check(item):
        (d, q), p, row = item
        try:
            failure, error = partial(s, row), False
        except Exception:
            failure, error = None, True
        return dict(id=p, day=d, quarter=q, failure=failure, error=error)

    results = retained.copy()
    tick = start = time.monotonic()
    count = sum(bool(r["failure"]) for r in retained)
    errors = sum(bool(r["error"]) for r in retained)
    with ThreadPoolExecutor(options.readers) as pool:
        while len(results) < options.limit:
            batch = []
            for k, v in need.items():
                if v["left"] <= 0 or not v["candidates"]:
                    continue
                width = min(len(v["candidates"]), 2 if v["n"] < 10 else 8)
                for _ in range(min(width, options.limit-len(results)-len(batch))):
                    batch.append((k, *v["candidates"].popleft()))
                if len(batch) >= 4*options.readers:
                    break
            if not batch:
                break
            for r in pool.map(check, batch):
                results.append(r)
                v = need[r["day"], r["quarter"]]
                v["n"] += 1
                v["left"] -= int(not r["failure"])
                errors += int(r["error"])
                count += int(bool(r["failure"]))
                if time.monotonic()-tick > 50:
                    log("queue", checked=len(results), rejected=count, errors=errors,
                        remaining=sum(t["left"] > 0 for t in need.values()))
                    tick = time.monotonic()
                    write_rows(out/"partial.jsonl", results)
            # Rotate after every pass so one faulty day cannot starve later dates.
            order = list(need)
            order.sort(key=lambda k: need[k]["n"])
            need = {k: need[k] for k in order}
    table = write_rows(out/"screen.jsonl", results)
    proof = dict(inventory=digest, table=table, rejected=count, errors=errors, checked=len(results),
                 unresolved=[k for k,v in need.items() if v["left"] > 0 and v["candidates"]],
                 exhausted=[k for k,v in need.items() if v["left"] > 0 and not v["candidates"]],
                 seconds=time.monotonic()-start, stratum=name, resumed=len(retained),
                 checkpoint=options.resume_sha)
    save(out/"proof.json", proof)
    log("prefetch", checked=len(results), rejected=count, errors=errors, seconds=proof["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("stratum")
    ap.add_argument("--start", default="0001-01-01")
    ap.add_argument("--stop", default="9999-01-01")
    ap.add_argument("--readers", type=int, default=4)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--leave-front", type=int, default=0,
                    help="Leave this many unexamined positions per queue to the active collector")
    ap.add_argument("--good", type=int, default=2)
    ap.add_argument("--open-slots", type=Path, help="Restrict speculative reads to incomplete queues")
    ap.add_argument("--minimum-rejected", type=int, default=0)
    ap.add_argument("--previous", type=Path, nargs="*", default=[])
    ap.add_argument("--resume", type=Path, help="An immutable partial.jsonl from the same queue")
    ap.add_argument("--resume-sha")
    opt = ap.parse_args()
    target, = (s for s in plan(opt.plan) if stem(s) == opt.stratum and s["family"] == "Orcasound")
    screen(target, opt.root, opt.out, opt)
