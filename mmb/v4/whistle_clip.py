"""Use one clip vector per whistle; the network API never receives the class labels."""

from __future__ import annotations

import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

from mmb.io import log, read, reserve, rows, save, sha256


def prepare(base, rate, source_rate=44100):
    from mmb.bandwidth import convert

    lock = read(base / "pack.json")
    if source_rate not in (16000, 44100):
        raise ValueError("source rate")
    audio = f"audio{source_rate}.f32"
    if rate not in (24000, 32000):
        raise ValueError("backend rate")
    if (
        sha256(base / "samples.jsonl") != lock["samples"]
        or sha256(base / audio) != lock["files"][audio]
    ):
        raise ValueError("input view")
    wave = np.memmap(base / audio, dtype="<f4", mode="r")
    where = Path(os.environ["TMPDIR"])
    reserve(where, rate * 3 * lock["unique"] * 4)
    dest = np.memmap(
        where / f"ow{rate}.f32", mode="w+", dtype="<f4", shape=(lock["unique"], 3 * rate)
    )
    tic = time.monotonic()
    for i, r in enumerate(rows(base / "samples.jsonl")):
        start, n = r[str(source_rate)]
        x = convert(wave[start : start + n], source_rate, rate)
        dest[i, : len(x)] = x
        dest[i, len(x) :] = 0
        if time.monotonic() - tic >= 55:
            log("resampled", n=i, hz=rate)
            tic = time.monotonic()
    assert i + 1 == len(dest)
    dest.flush()
    save(
        where / f"ow{rate}.json",
        dict(source=source_rate, target=rate, pack=sha256(base / "pack.json"), n=len(dest)),
    )
    log("clip_view", count=len(dest), hz=rate, source=source_rate)


class Perch:
    hz = 32000
    width = 160000

    def __init__(self):
        import tensorflow as tf

        from mmb.perch import PAGE

        self.tf = tf
        p = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench/v3_perch"
        proof = read(p / "weights.json")
        raw = p / "perch_v2_2.tar.gz"
        self.digest = sha256(raw)
        if self.digest != proof["sha256"] or proof["page"] != PAGE:
            raise ValueError("Perch input")
        dest = Path(os.environ["TMPDIR"]) / "perch_whistle"
        dest.mkdir()
        with tarfile.open(raw) as z:
            for m in z.getmembers():
                if m.isdir():
                    continue
                f = (dest / m.name).resolve()
                if not f.is_relative_to(dest) or not m.isfile():
                    raise ValueError("weight archive")
                f.parent.mkdir(exist_ok=True, parents=True)
                f.write_bytes(z.extractfile(m).read())
        (directory,) = [f.parent for f in dest.rglob("saved_model.pb")]
        self.version = tf.__version__
        self.module = tf.saved_model.load(str(directory))
        self.encode = self.module.signatures["serving_default"]
        log("perch_ready", version=self.version, gpus=len(tf.config.list_physical_devices("GPU")))

    def __call__(self, x):
        return self.encode(inputs=self.tf.constant(x))["embedding"].numpy(), None


def encode(name, base):
    from .clip_backend import Bird, Whale

    start = tick = time.monotonic()
    model = {"perch_v2_2": Perch, "gmwm": Whale, "bird": Bird}[name]()
    rate = model.hz
    lock = read(base / "pack.json")
    x = np.memmap(Path(os.environ["TMPDIR"]) / f"ow{rate}.f32", mode="r", dtype="<f4").reshape(
        -1, rate * 3
    )
    if len(x) != lock["unique"]:
        raise ValueError("input length")
    left = rate if name == "gmwm" else 0
    right = model.width - rate * 3 - left
    view = read(Path(os.environ["TMPDIR"]) / f"ow{rate}.json")
    if view["pack"] != sha256(base / "pack.json") or view["target"] != rate or view["n"] != len(x):
        raise ValueError("different waveform view")
    label = name + "_16" if view["source"] == 16000 else name
    target = Path(os.environ["MMB_OUT"]) / label
    target.mkdir()
    path = target / "features.npy"
    width = 1536 if name == "perch_v2_2" else 1280
    dest = np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=(len(x), 1, width))
    for i in range(0, len(x), 32):
        y = model(np.pad(x[i : i + 32], ((0, 0), (left, right))))[0]
        if not np.isfinite(y).all() or y.shape != (len(x[i : i + 32]), width):
            raise FloatingPointError("clip vector")
        dest[i : i + len(y), 0] = y
        if time.monotonic() - tick >= 55:
            tick = time.monotonic()
            log(
                "clip_vectors",
                model=name,
                done=i + len(y),
                n=len(x),
                seconds=tick - start,
                errors=0,
            )
    dest.flush()
    if np.std(dest[:1000], axis=0).mean() <= 1.0e-9:
        raise ValueError("collapsed output")
    save(
        target / "receipt.json",
        dict(
            model=label,
            depths=[1],
            width=width,
            n=len(x),
            rate=rate,
            version=model.version,
            weights=model.digest,
            features=sha256(path),
            pack=sha256(base / "pack.json"),
            original=view["source"],
            seconds=time.monotonic() - start,
            pad=[left, right],
        ),
    )
    log("clip_vectors_complete", model=name, n=len(x), errors=0)
    if "--include-site" in sys.argv:
        if name != "perch_v2_2":
            raise ValueError("expected Perch")
        from .clip_infer import run

        run(name, model)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(
            Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) == 5 else 44100
        )
    else:
        encode(sys.argv[1], Path(sys.argv[2]))
