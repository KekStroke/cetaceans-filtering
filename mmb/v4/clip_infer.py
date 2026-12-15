"""Single-vector models. No frame or event predictions from padding."""

import os
import sys
import time
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256, write_rows

from .clip_backend import Bird, Whale


def run(name, net=None):
    if net is None:
        net = {"gmwm": Whale, "bird": Bird}[name]()
    dim = 1536 if name == "perch_v2_2" else 1280
    folder = Path(os.environ["TMPDIR"]) / "pack"
    proof = read(folder / "pack.json")
    out = Path(os.environ["MMB_OUT"])
    if net.hz != proof["hz"]:
        raise ValueError("sample rate")
    for task in ("species", "clips", "time", "prompts"):
        if task == "species" and "species" not in proof["sizes"]:
            continue
        width = net.hz * (3 if task == "species" else 1)
        x = np.memmap(folder / (task + ".f32"), mode="r", dtype="<f4").reshape(-1, width)
        dest = out / task / name if task == "species" else folder / task
        if task != "species" and name == "perch_v2_2":
            dest = out / "vectors" / task
        dest.mkdir(exist_ok=False, parents=True)
        assert len(x) == proof["sizes"][task] and width <= net.width
        start = tick = time.monotonic()
        path = dest / "features.npy"
        z = np.lib.format.open_memmap(path, mode="w+", shape=(len(x), 1, dim), dtype=np.float32)
        for i in range(0, len(x), 32):
            left = (net.width - width) // 2 if name == "gmwm" else 0
            batch = np.pad(x[i : i + 32], ((0, 0), (left, net.width - width - left)))
            val = net(batch)[0]
            if val.shape != (len(batch), dim) or not np.isfinite(val).all():
                raise FloatingPointError("nonfinite representation")
            if task != "species":
                val = val / np.maximum(np.linalg.norm(val, axis=1, keepdims=True), 1.0e-8)
            z[i : i + len(val), 0] = val
            if time.monotonic() - tick > 55:
                log(
                    "clip_features",
                    model=name,
                    task=task,
                    done=i + len(val),
                    total=len(x),
                    errors=0,
                )
                tick = time.monotonic()
        z.flush()
        if np.std(z[:256], axis=0).mean() < 1e-9:
            raise ValueError("collapsed representation")
        save(
            dest / "receipt.json",
            dict(
                model=name,
                task=task,
                depths=[1],
                shape=list(z.shape),
                inputs=proof["origin"],
                context=net.width,
                hz=net.hz,
                valid=width,
                model_sha=net.digest,
                index_sha=write_rows(dest / "index.jsonl", rows(folder / (task + ".jsonl"))),
                features_sha=sha256(path),
                frames=False,
                seconds=time.monotonic() - start,
            ),
        )
        log("pooled", task=task, n=len(x), duration=time.monotonic() - start)


if __name__ == "__main__":
    if sys.argv[1] not in ("gmwm", "bird"):
        raise ValueError("backend")
    run(sys.argv[1])
