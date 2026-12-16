"""Compact, deduplicated waveform views for the independent whistle tasks."""

from __future__ import annotations

import hashlib
import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft

from mmb.bandwidth import convert
from mmb.io import log, read, reserve, rows, save, sha256, write_rows

from .activity import features

RATES = (16000, 44100)


def spectral(x):
    if len(x) < 400:
        x = np.pad(x, (0, 400 - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    spec = fft.rfft(frames * np.hanning(400)[None], n=512, axis=1)
    power = np.square(np.abs(spec[:, 1:])).reshape(len(frames), 64, 4).sum(2)
    z = np.log(power + 1.0e-12)
    return np.r_[z.mean(0), z.std(0), z.max(0)]


def make(out, source, original=None):
    """Whistle-only runs do not need the optional matched Watkins cohort."""
    checks = [(source, "receipt.json")]
    if original is not None:
        checks.append((original, "roles.json"))
    for root, filename in checks:
        if not root.is_absolute() or not (root / filename).is_file():
            raise ValueError("inputs")
    proof = read(source / "receipt.json")
    if sha256(source / "roles.jsonl") != proof["index"]:
        raise ValueError("whistle roles changed")
    order = list(rows(source / "roles.jsonl"))
    cache = {}
    output = []
    compact = []
    spectra = []
    binary = []
    binary_ids = []
    tic = time.monotonic()
    reserve(out, 5 * 2**30)
    with ExitStack() as stack:
        raw = {hz: stack.enter_context((out / f"audio{hz}.f32").open("xb")) for hz in RATES}
        ix = {}
        for record in order:
            f = record["file"]
            if f not in cache:
                path = source / f
                if path.parent != source or sha256(path) != proof["files"][f]:
                    raise ValueError("changed raw file")
                cache[f] = np.memmap(path, dtype="<f4", mode="r")
            view = cache[f][record["start"] : record["start"] + record["n"]]
            if hashlib.sha256(view).hexdigest() != record["pcm"]:
                raise ValueError("input hash")
            k = (record["pcm"], record["rate"])
            if k not in ix:
                entry = {}
                for rate, h in raw.items():
                    a = convert(view, record["rate"], rate).astype("<f4")
                    if not np.isfinite(a).all() or len(a) > rate * 3 or not len(a):
                        raise ValueError("resampling")
                    entry[str(rate)] = [h.tell() // 4, len(a)]
                    h.write(a)
                    if rate == 16000:
                        spectra.append(spectral(a))
                ix[k] = len(compact)
                compact.append(entry)
            if record["task"] == "binary":
                binary_ids.append(record["id"])
                binary.append(convert(view, record["rate"], 16000))
            output.append(dict(id=record["id"], task=record["task"], ix=ix[k]))
            if time.monotonic() - tic > 55:
                tic = time.monotonic()
                log("compact", processed=len(output), unique=len(compact), errors=0)
    if len(order) != proof["rows"] or len({r["id"] for r in output}) != len(order):
        raise ValueError("incomplete waveform view")
    activity = np.concatenate(
        [
            features(np.stack(binary[j : j + 128]), 16000, frames=20)
            for j in range(0, len(binary), 128)
        ]
    )
    np.savez(
        out / "diagnostic.npz",
        id=np.asarray(binary_ids),
        scores=activity,
        spectrum=np.stack(spectra),
    )
    native = []
    species = None
    if original is not None:
        path = original / "species.jsonl"
        if sha256(path) != read(original / "roles.json")["species"]:
            raise ValueError("Watkins roles")
        with (out / "species.f32").open("xb") as h:
            for r in rows(path):
                if sha256(Path(r["path"])) != r["sha256"]:
                    raise ValueError("changed Watkins source")
                wave, rate = sf.read(r["path"], dtype="float32", always_2d=True)
                a = convert(wave[: 3 * rate, r["channel"]], rate, 44100).astype("<f4")
                if not np.isfinite(a).all() or not 0 < len(a) <= 3 * 44100:
                    raise ValueError("native signal")
                native.append(dict(id=r["id"], hz=rate, start=h.tell() // 4, n=len(a)))
                h.write(a)
                if time.monotonic() - tic > 55:
                    tic = time.monotonic()
                    log("native_species", done=len(native), errors=0)
        if len(native) != 1579:
            raise ValueError("native coverage")
        species = sha256(path)
    files = {f.name: sha256(f) for f in sorted(out.glob("*.f32"))}
    result = dict(
        files=files,
        diagnostic=sha256(out / "diagnostic.npz"),
        native=write_rows(out / "native.jsonl", native),
        samples=write_rows(out / "samples.jsonl", compact),
        ids=write_rows(out / "ids.jsonl", output),
        species=species,
        whistles=proof["index"],
        unique=len(compact),
        n=len(order),
    )
    save(out / "pack.json", result)
    log("packed", n=len(order), unique=len(compact), native=len(native), errors=0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "original", nargs="?", type=Path, help="Optional directory with locked Watkins roles"
    )
    args = parser.parse_args()
    dest = Path(os.environ["MMB_Y"]) / "datasets/marine-mammal-bench" / os.environ["MMB_JOB"]
    dest.mkdir(exist_ok=False, parents=True)
    make(dest, args.source, args.original)
    save(Path(os.environ["MMB_OUT"]) / "checked.json", read(dest / "pack.json"))
