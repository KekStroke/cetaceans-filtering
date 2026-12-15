"""Inventory of the two manually annotated Dryad partitions. No persistent audio."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from mmb.io import log, reserve, save, sha256, write_rows

DOI = "10.5061/dryad.x0k6djj2d"
VERSION = 469775
FILES = [
    {
        "name": "01_Training_Data_w_Annotations.zip",
        "role": "train",
        "size": 1142854585,
        "sha256": "720af76d4eaf26dd64c81d17535f283f6695afa0ee511401dc84083d1c2234f4",
        "number": "5014312",
    },
    {
        "name": "02_Evaluation_Data_w_Annotations.zip",
        "role": "evaluation",
        "size": 1497637162,
        "sha256": "fe55f16ed52cae03e8d9293a062941c524cad67b6c9586f738e09a05e934e428",
        "number": "5014313",
    },
]


def local_copy(outer, f, target):
    """Read the user's downloaded collection. Never unpack arbitrary archive paths."""
    with zipfile.ZipFile(outer) as bundle:
        matches = [
            p
            for p in bundle.infolist()
            if PurePosixPath(p.filename).name == f["name"]
            and "__MACOSX" not in PurePosixPath(p.filename).parts
        ]
        if len(matches) != 1 or matches[0].file_size != f["size"]:
            raise ValueError("absent, ambiguous or incomplete annotated partition")
        with bundle.open(matches[0]) as source, target.open("xb") as tmp:
            shutil.copyfileobj(source, tmp, 1 << 20)
    if target.stat().st_size != f["size"] or sha256(target) != f["sha256"]:
        raise ValueError("provider SHA-256 mismatch")
    log("archive_verified", name=f["role"], n=f["size"])
    return f["name"]


def audio(raw):
    with sf.SoundFile(io.BytesIO(raw)) as src:
        hz = src.samplerate
        count = 0
        sha = hashlib.sha256()
        loud = 0.0
        for block in src.blocks(blocksize=262144, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("invalid audio")
            count += len(block)
            loud = max(loud, float(np.max(np.abs(block))))
            sha.update(block.astype("<f4", copy=False).tobytes())
        if not count or count != len(src) or not hz:
            raise ValueError("missing frames")
        return dict(
            hz=hz,
            frames=count,
            seconds=count / hz,
            channels=src.channels,
            pcm=sha.hexdigest(),
            peak=loud,
        )


def inspect(f, path, dest):
    waves, marks, errors = [], [], []
    columns = Counter()
    others = Counter()
    excluded = 0
    last = time.monotonic()
    archives = 0
    expanded = 0

    def visit(stream, prefix, depth):
        nonlocal excluded, last, archives, expanded
        if depth > 6:
            raise ValueError("too many ZIP layers")
        with zipfile.ZipFile(stream) as arc:
            archives += 1
            for member in arc.infolist():
                name = member.filename.replace("\\", "/")
                p = PurePosixPath(name)
                expanded += member.file_size
                if (
                    p.is_absolute()
                    or ".." in p.parts
                    or member.file_size > 2**31
                    or expanded > 32 * 2**30
                ):
                    raise ValueError("member or extraction budget")
                key = prefix + name
                if member.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts:
                    continue
                if "sanctsound" in key.lower():
                    excluded += 1
                    continue
                suffix = p.suffix.lower()
                if suffix == ".zip":
                    with tempfile.TemporaryFile(dir=path.parent) as child:
                        with arc.open(member) as source:
                            shutil.copyfileobj(source, child, 1 << 20)
                        if child.tell() != member.file_size:
                            raise ValueError("nested ZIP size")
                        child.seek(0)
                        visit(child, key + "!/", depth + 1)
                elif suffix == ".wav":
                    try:
                        waves.append(dict(path=key, **audio(arc.read(member))))
                    except (RuntimeError, ValueError, OSError) as e:
                        errors.append(dict(path=key, error=type(e).__name__))
                elif suffix == ".txt":
                    raw = arc.read(member)
                    try:
                        s = raw.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        s = raw.decode("cp1252")
                    reader = csv.DictReader(io.StringIO(s), delimiter="\t")
                    fields = tuple(a.strip() for a in (reader.fieldnames or []))
                    if not any("time (s)" in a.lower() for a in fields):
                        others["non_table"] += 1
                        continue
                    columns[fields] += 1
                    for r in reader:
                        data = {k.strip(): v.strip() for k, v in r.items() if k and v}
                        if data:
                            marks.append(dict(path=key, fields=data))
                else:
                    others[suffix] += 1
                if time.monotonic() - last > 55:
                    log(
                        "audit",
                        name=f["role"],
                        n=len(waves),
                        annotations=len(marks),
                        errors=len(errors),
                    )
                    last = time.monotonic()

    visit(path, "", 0)
    if not waves or not marks:
        raise ValueError("missing annotated audio")
    head = f["role"]
    receipts = dict(
        waves=write_rows(dest / (head + "_waves.jsonl"), waves),
        marks=write_rows(dest / (head + "_marks.jsonl"), marks),
    )
    return dict(
        **f,
        archives=archives,
        annotations=len(marks),
        waves=len(waves),
        hours=sum(r["seconds"] for r in waves) / 3600,
        unknown=dict(others),
        excluded=excluded,
        fields=[dict(fields=list(k), tables=n) for k, n in columns.items()],
        rates=dict(Counter(r["hz"] for r in waves)),
        channels=dict(Counter(r["channels"] for r in waves)),
        zero=sum(r["peak"] == 0 for r in waves),
        errors=errors,
        receipts=receipts,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("collection", type=Path)
    outer = parser.parse_args().collection
    if not outer.is_absolute() or not outer.is_file():
        raise ValueError("downloaded ZIP required")
    scratch = Path(os.environ["TMPDIR"])
    out = Path(os.environ["MMB_OUT"])
    reserve(out, 80 << 20)
    if shutil.disk_usage(scratch).free < 4 * 2**30:
        raise OSError("scratch budget")
    archive_digest = sha256(outer)
    save(out / "outer.json", dict(bytes=outer.stat().st_size, sha256=archive_digest))
    results = {}
    log("start", doi=DOI, version=VERSION)
    for f in FILES:
        path = scratch / f["name"]
        link = local_copy(outer, f, path)
        result = inspect(f, path, out)
        results[f["role"]] = dict(result, download=link)
        save(
            out / "inventory.json",
            dict(doi=DOI, version=VERSION, license="CC0-1.0", partitions=results),
        )
        log(
            "partition",
            name=f["role"],
            files=result["waves"],
            rows=result["annotations"],
            errors=len(result["errors"]),
        )
    save(
        out / "verified.json",
        dict(
            archive_sha=archive_digest,
            bytes=outer.stat().st_size,
            inventory=sha256(out / "inventory.json"),
            errors=sum(len(r["errors"]) for r in results.values()),
        ),
    )
    log("inventory_end", errors=sum(len(r["errors"]) for r in results.values()))


if __name__ == "__main__":
    main()
