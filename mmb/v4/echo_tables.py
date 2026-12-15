"""Retrieve the tiny reference coefficient tables by commit and verify git blob IDs."""

from __future__ import annotations

import hashlib
import io
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from mmb.io import log, read, save, sha256


def coefficients(root):
    lock = read(Path(__file__).with_name("echo_tables.json"))
    params = {}
    for key, entry in lock["mat"].items():
        raw = (root / (key + ".mat")).read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if len(raw) != entry["bytes"] or blob != entry["blob"]:
            raise ValueError(f"reference table changed: {key}")
        data = np.asarray(loadmat(io.BytesIO(raw), variable_names=[key])[key], float).ravel()
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("bad parameters")
        params[key] = data
    return params


def fetch(root):
    spec = Path(__file__).with_name("echo_tables.json")
    lock = read(spec)
    base = "https://raw.githubusercontent.com/Project-CETI/click-detector/" + lock["sha"]
    root.mkdir(exist_ok=False, parents=True)
    files = {}
    for k, meta in lock["mat"].items():
        if not k.replace("_", "").isalnum() or meta["bytes"] > 4096:
            raise ValueError("unexpected table")
        path = root / (k + ".mat")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(base + "/" + path.name, timeout=22) as handle:
                    raw = handle.read(meta["bytes"] + 1)
                if len(raw) != meta["bytes"]:
                    raise ValueError("wrong size")
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        path.write_bytes(raw)
        files[path.name] = sha256(path)
    params = coefficients(root)
    save(
        root / "verified.json",
        dict(
            source=base,
            sha=lock["sha"],
            inputs=files,
            lock=sha256(spec),
            shapes={k: len(v) for k, v in params.items()},
        ),
    )
    log("verified_tables", tables=len(params), errors=0)


if __name__ == "__main__":
    fetch(Path(os.environ["MMB_OUT"]) / "parameters")
