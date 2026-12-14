"""Small, durable metadata operations shared by preparation and scoring."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def canonical(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def save(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical(row) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
    stage = Path(tmp.name)
    if stage.read_bytes() != payload:
        raise IOError(f"readback mismatch at {path.name}")
    os.replace(stage, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        for row in records:
            raw = (canonical(row) + "\n").encode("utf-8")
            h.update(raw)
            tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
    stage = Path(tmp.name)
    if sha256(stage) != h.hexdigest():
        raise IOError(f"readback mismatch at {path.name}")
    os.replace(stage, path)
    return h.hexdigest()


def reserve(root: Path, more=0, floor_gib=20):
    free = shutil.disk_usage(root).free
    if free < more + floor_gib * 2**30:
        raise OSError(28, f"storage guard: free={free} request={more} reserve_gib={floor_gib}")
    return free


def log(stage, **fields):
    print(canonical(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         stage=stage, **fields)), flush=True)
