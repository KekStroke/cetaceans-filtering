"""Verify the immutable release and materialize only the paths local to this worker."""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .io import key, log, read, reserve, rows, save, sha256, write_rows


def install(root, dest, entry, scratch):
    rel = Path(entry["relative_path"])
    uid = entry["parent_id"]
    if (rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "audio"
            or rel.name != uid+".flac" or rel.parent.name != uid[:2]):
        raise ValueError("invalid parent path")
    path = root/rel
    h = entry["master_sha256"]
    if path.is_symlink() or root.resolve() not in path.resolve().parents or path.stat().st_size != int(entry["master_bytes"]):
        raise ValueError("file outside manifest")
    if scratch:
        target = dest/rel
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            temp = target.with_suffix(".partial")
            shutil.copyfile(path, temp)
            if sha256(temp) != h:
                raise IOError("master digest " + uid)
            os.replace(temp, target)
            return str(target)
        path = target
    if sha256(path) != h:
        raise IOError("master digest " + uid)
    return str(path)


def localize(root, dest, acceptance, workers=4, scratch=True):
    release = root/"release"
    if sha256(release/"acceptance.json") != acceptance:
        raise ValueError("unrecognized acceptance")
    proof = read(release/"acceptance.json")
    expected = dict(train=410400, validation=21600)
    if proof["roles"] != expected or proof["release"] != "ssl300-random-v2":
        raise ValueError("wrong release")
    for file, k in (("windows.jsonl", "windows"), ("parents.tsv", "parents"), ("plan.tsv", "plan"),
                    ("calendar.json", "calendar")):
        if sha256(release/file) != proof[k+"_sha"]:
            raise ValueError(file)
    with (release/"parents.tsv").open(encoding="utf-8") as handle:
        parents = list(csv.DictReader(handle, delimiter="\t"))
    if len(parents) != proof["parents"] or sum(int(r["master_bytes"]) for r in parents) != proof["master_bytes"]:
        raise ValueError("parent table")
    dest.mkdir(parents=True, exist_ok=True)
    reserve(dest, (proof["master_bytes"] if scratch else 0)+2**30)
    log("localizing", files=len(parents), bytes=proof["master_bytes"], scratch=scratch, workers=workers)
    local = {}
    tic = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for r, path in zip(parents, pool.map(lambda p: install(root, dest, p, scratch), parents)):
            local[r["parent_id"]] = path
            if time.monotonic()-tic > 55:
                log("copy", files=len(local), total=len(parents))
                tic = time.monotonic()
    if len(local) != proof["parents"]:
        raise ValueError("ambiguous parent")

    def translated(split):
        for row in rows(release/"windows.jsonl"):
            if row["split"] != split:
                continue
            p = row["parent_id"]
            if row["window_id"] != key(proof["release"], p, row["channel"], row["start_sample_32k"]):
                raise ValueError("window id")
            row["master_path"] = local[p]
            counts[split] += 1
            yield row

    counts = Counter()
    outputs = {}
    for role, subset in (("train", "pretrain"), ("validation", "valid_0")):
        outputs[subset] = write_rows(dest/"manifest"/(subset+".jsonl"), translated(role))
    if counts != expected or sha256(release/"windows.jsonl") != proof["windows_sha"]:
        raise ValueError("window receipt")
    save(dest/"localized.json", dict(parent=acceptance, windows_sha=proof["windows_sha"], outputs=outputs))
    log("localized", windows=counts, index=proof["windows_sha"], parents=len(local))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("acceptance")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--in-place", action="store_true")
    args = p.parse_args()
    localize(args.root.resolve(), args.dest.resolve(), args.acceptance, args.workers, not args.in_place)
