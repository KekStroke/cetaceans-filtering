"""Temporary waveforms for clip-only backends. CPU only, separate source decisions."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from mmb.catalogue import SEEDS, restore, source_heads
from mmb.features import Inputs, clip_windows, save_array
from mmb.field import field_inputs, prompt_inputs
from mmb.io import log, read, reserve, rows, save, sha256, write_rows

ROOT = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
LOCAL = Path(os.environ["TMPDIR"]) / "pack"
OUT = Path(os.environ["MMB_OUT"])


def describe():
    audio = Inputs(Path(os.environ.get("MMB_AUDIO", ROOT / "v3_audio")))
    route = Path(os.environ.get("MMB_ROUTE", ROOT / "v3_route"))
    info = read(route / "route.json")
    if (
        sha256(route / "route.jsonl") != info["route"]
        or sha256(audio.root / "audio.json") != info["base"]
    ):
        raise ValueError("route receipt")
    spans, idx = [], []
    for r in audio.records("clips"):
        start = len(spans)
        spans.extend(clip_windows(r["offset"], r["samples"]))
        idx.append(dict(id=r["id"], start=start, stop=len(spans)))
    if not spans or not idx or idx[-1]["stop"] != len(spans):
        raise ValueError("invalid catalogue windows")
    labels = {r["id"]: r for r in rows(route / "route.jsonl") if r["task"] == "field"}
    grid, files = field_inputs(audio, labels)
    pcm, cuts, prompts = prompt_inputs(Path(os.environ.get("MMB_STRICT", ROOT / "v3_strict")))
    if not (files and prompts and len(files) == len(labels) == len({f["id"] for f in files})):
        raise ValueError("field route mismatch")
    return audio, [
        ("clips", spans, idx, audio.pcm),
        ("time", grid, files, audio.pcm),
        ("prompts", cuts, prompts, pcm),
    ]


def prepare(hz, site_only=False):
    audio, groups = describe()
    LOCAL.mkdir(parents=True, exist_ok=False)
    reserve(LOCAL, 22 * 2**30)
    log("temporary_inputs", tasks=[(n, len(s)) for n, s, _, _ in groups], hz=hz)
    meta = read(audio.root / "audio.json")
    if sha256(audio.root / "mono16.f32") != meta["hashes"]["mono16.f32"]:
        raise IOError("audio")
    if not site_only:
        source = ROOT / "v3_perch"
        proof = read(source / "audio32.json")
        assert (
            sha256(source / "clips.f32") == proof["inputs"]
            and sha256(source / "index.jsonl") == proof["ids"]
        )
        a = np.memmap(source / "clips.f32", dtype="<f4", mode="r").reshape(1579, 96000)
        idx = list(rows(source / "index.jsonl"))
        write_rows(LOCAL / "species.jsonl", idx)
        with (LOCAL / "species.f32").open("wb") as f:
            for j in range(0, len(a), 32):
                v = a[j : j + 32] if hz == 32000 else resample_poly(a[j : j + 32], 3, 4, axis=1)
                v.astype("<f4").tofile(f)
        log("species_ready", samples=hz * 3)
    tick = time.monotonic()
    for name, spans, index, pcm in groups:
        write_rows(LOCAL / (name + ".jsonl"), index)
        with (LOCAL / (name + ".f32")).open("wb") as stream:
            for j in range(0, len(spans), 64):
                sub = spans[j : j + 64]
                x = np.zeros((len(sub), 16000), np.float32)
                for i, s in enumerate(sub):
                    x[i, s.pad_left : s.pad_left + s.length] = pcm[s.offset : s.offset + s.length]
                y = resample_poly(x, hz // 8000, 2, axis=1, window=("kaiser", 8.6))
                assert y.shape == (len(sub), hz) and np.isfinite(y).all()
                y.astype("<f4").tofile(stream)
                if time.monotonic() - tick > 55:
                    log("clip_pack", task=name, done=j, total=len(spans), errors=0)
                    tick = time.monotonic()
        log("packed", task=name, n=len(spans))
    save(
        LOCAL / "pack.json",
        dict(
            hz=hz,
            origin=sha256(audio.root / "audio.json"),
            sizes={n: len(s) for n, s, _, _ in groups} | ({} if site_only else dict(species=1579)),
        ),
    )


def heads(name):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    log(
        "torch",
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        omp=os.environ["OMP_NUM_THREADS"],
        mkl=os.environ["MKL_NUM_THREADS"],
        openblas=os.environ["OPENBLAS_NUM_THREADS"],
    )
    audio, groups = describe()
    dest = OUT / "field" / name
    src = dest / "source"
    folder = Path(os.environ.get("MMB_VECTORS", LOCAL))
    f = folder / "clips"
    for task, _, index, _ in groups:
        record = read(folder / task / "receipt.json")
        if (
            record["task"] != task
            or record["model"] != name
            or record["inputs"] != sha256(audio.root / "audio.json")
            or sha256(folder / task / "features.npy") != record["features_sha"]
            or sha256(folder / task / "index.jsonl") != record["index_sha"]
            or list(rows(folder / task / "index.jsonl")) != index
        ):
            raise ValueError("mismatched site input")
    source_heads(audio.root, f, src, [1], device="cpu")
    target = dest / "field"
    target.mkdir(parents=True, exist_ok=False)
    arrays = []
    for k, spans, idx, _ in groups[1:]:
        z = np.load(folder / k / "features.npy", allow_pickle=False, mmap_mode="r")
        if (
            z.shape != (len(spans), 1, 1536 if name == "perch_v2_2" else 1280)
            or not np.isfinite(z).all()
        ):
            raise ValueError("field input shape")
        arrays.append(z)
    record = dict(
        model=name,
        heads_sha=sha256(src / "trained.json"),
        seeds={},
        steps=write_rows(target / "time.jsonl", groups[1][2]),
        prompts=write_rows(target / "prompts.jsonl", groups[2][2]),
        no_center_steps=[],
        no_center_prompts=[],
        step_features=save_array(target / "time.npy", arrays[0]),
        prompt_features=save_array(target / "prompts.npy", arrays[1]),
    )
    for seed in SEEDS:
        info, w, b = restore(src, seed)
        assert info["selected"] == 0
        a, c = [x[:, 0] @ w[0] + b[0] for x in arrays]
        path = target / (str(seed) + ".npz")
        np.savez(
            path,
            time_logits=a,
            time_probs=torch.from_numpy(a).softmax(-1).numpy(),
            prompt_logits=c,
            prompt_probs=torch.from_numpy(c).softmax(-1).numpy(),
            threshold=info["calibration"]["threshold"],
            seed=seed,
            depth=1,
            step=info["step"],
        )
        record["seeds"][str(seed)] = sha256(path)
    save(target / "predicted.json", record)
    save(
        OUT / "field/transfer.json",
        {name: dict(source=sha256(src / "trained.json"), field=sha256(target / "predicted.json"))},
    )
    log("clip_complete", model=name, errors=0, seeds=list(SEEDS))


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        prepare(int(sys.argv[2]), site_only="--site-only" in sys.argv)
    elif sys.argv[1] == "heads":
        heads(sys.argv[2])
    else:
        raise ValueError("unknown stage")
