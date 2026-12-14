"""Verification of local owner-supplied denominators and source identity.

Keep the privately approved JSON alongside the data. The same path and
digest are used at ingestion, coverage checks and final aggregation.
"""
from __future__ import annotations

from functools import lru_cache
from math import isfinite
import os
from pathlib import Path

from .io import read, sha256


def check(spec):
    keys = ("files","days","events","isolated","pairs","clips","background")
    if (spec["version"] != 1 or any(type(spec[k]) is not int or spec[k] <= 0 for k in keys)
            or len(spec["support"]) != 11 or any(type(v) is not int or v <= 0 for v in spec["support"])
            or spec["isolated"] > sum(spec["support"]) or sum(spec["support"]) > spec["events"]
            or spec["days"] > spec["files"] or spec["background"] >= spec["clips"]
            or not isfinite(spec["seconds"]) or spec["seconds"] <= 0
            or len(bytes.fromhex(spec["manifest"])) != 32):
        raise ValueError("invalid field support specification")
    return dict(spec, usable=sum(spec["support"]))


@lru_cache(maxsize=2)
def _load(path, digest):
    if not path or not digest:
        raise ValueError("set MMB_FIELD_SPEC and MMB_FIELD_SHA to the owner's approved local file and SHA-256")
    file = Path(path)
    if not file.is_absolute() or not file.is_file() or sha256(file) != digest:
        raise ValueError("field support specification has changed")
    return check(read(file))


def owner():
    return _load(os.environ.get("MMB_FIELD_SPEC"),os.environ.get("MMB_FIELD_SHA"))
