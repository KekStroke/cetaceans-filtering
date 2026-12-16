"""Keep the training slot (including its mask and DDP rank) fixed, substituting only training audio."""

import hashlib
import os
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, sha256


def contract(index):
    location = os.environ.get("MMB_TRAIN_SAMPLE")
    if not location:
        return {}
    file = Path(location)
    if not file.is_absolute() or file.stem not in ("sample", "energy") or file.suffix != ".npz":
        raise ValueError("unrecognized training sampler")
    meta = read(file.with_name("verified.json"))
    if (
        sha256(file) != meta[file.stem]
        or meta["windows_sha"] != index
        or meta["slots"] != 410400
        or meta["seed"] != 17
        or not meta["validation_unchanged"]
    ):
        raise ValueError("sampler checksum, size, seed or release")
    return dict(
        sampler=file.stem,
        sampler_sha=meta[file.stem],
        control=meta["paired"],
        collision_batches=meta["batches"][file.stem]["remaining"],
    )


def mapping(ids):
    if not contract(os.environ.get("MMB_INDEX_SHA")):
        return None
    with np.load(os.environ["MMB_TRAIN_SAMPLE"], allow_pickle=False) as z:
        a = z["mapping"]
        if (
            a.dtype != np.int32
            or a.shape != ids.shape
            or a.min() < 0
            or a.max() >= len(ids)
            or not np.array_equal(z["identities"], ids)
            or np.bincount(a).max() > 3
            or z["targeted"].sum() != len(ids) // 2
            or not np.all(z["active"][a[z["targeted"]]])
        ):
            raise ValueError("sample index")
    a.flags.writeable = False
    return a


def check(report, step, audit):
    info = read(report / "contract.json")
    if "sampler" not in info:
        return
    if str(step) in info["control"]:
        for k, value in info["control"][str(step)].items():
            if audit[k] != value:
                raise ValueError("unpaired " + k)
    trace = [rows(report / "trace" / f"training-rank{rank}.jsonl") for rank in range(2)]
    order = np.array([a["rows"] + b["rows"] for a, b in zip(*trace)], dtype="<i8")
    if order.shape != (step, 80) or hashlib.sha256(order).hexdigest() != audit["order"]:
        raise ValueError("slot order")
    with np.load(os.environ["MMB_TRAIN_SAMPLE"], allow_pickle=False) as z:
        actual = z["mapping"][order]
        counts = np.bincount(actual.ravel(), minlength=len(z["mapping"]))
        repeats = np.flatnonzero(
            np.any(np.diff(np.sort(actual, axis=1), axis=1) == 0, axis=1)
        ).tolist()
        if repeats != [i for i in info["collision_batches"] if i < step]:
            raise ValueError("batch repeat count")
        for k in ("unique_train_windows", "repeated_windows", "missing_in_last_pass"):
            if k in audit:
                audit["slot_" + k] = audit.pop(k)
        audit.update(
            unique_train_windows=int((counts > 0).sum()),
            repeated_windows=int(counts.sum() - (counts > 0).sum()),
            audio_order=hashlib.sha256(z["identities"][actual].astype("<i8")).hexdigest(),
            occurrences=np.bincount(counts).tolist(),
            active_fraction=float(z["active"][actual].mean()),
            slot_masks=True,
            collision_batches=len(repeats),
        )
    log("sampler_verified", step=step, unique=audit["unique_train_windows"], repeats=len(repeats))
