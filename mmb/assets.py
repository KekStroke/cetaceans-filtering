"""Check public model data and adapter sources against the pinned inventory."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from .io import log, read, reserve, save, sha256


def pinned(name):
    return read(Path(__file__).with_name("weights.lock.json"))[name]


def validate(name, meta):
    lock = pinned(name)
    if name != meta["name"] or meta.get("revision") != lock["revision"]:
        raise ValueError("different model revision")
    expected = {Path(r["path"]).name:dict(sha256=r["sha256"],size=r["size"]) for r in meta["files"]}
    if len(expected)!=len(meta["files"]) or expected!=lock["files"]:
        raise ValueError("file digest or membership mismatch")
    return expected


def stage(folder, dest):
    root = dest/"weights"
    root.mkdir(parents=True,exist_ok=False)
    for name in sorted(read(Path(__file__).with_name("weights.lock.json"))):
        receipt = read(folder/name/"model.json")
        files = validate(name,receipt)
        reserve(dest,sum(r["size"] for r in files.values()))
        d = root/name
        d.mkdir()
        out = dict(name=name,revision=receipt.get("revision"),files=[])
        for r in receipt["files"]:
            p = Path(r["path"])
            if not p.is_absolute() or p.is_symlink() or not p.is_file() or p.stat().st_size != r["size"]:
                raise ValueError("unknown source")
            copy = d/p.name
            shutil.copyfile(p,copy)
            if sha256(copy)!=r["sha256"]:
                raise ValueError("changed asset")
            out["files"].append(dict(files[p.name],path=copy.relative_to(dest).as_posix()))
        validate(name,out)
        save(d/"model.json",out)
        log("staged",model=name,n=len(files))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    stage(args.source,args.destination)
