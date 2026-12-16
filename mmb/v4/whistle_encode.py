"""One label-blind pass per unique whistle, plus a matched native-band control."""

from __future__ import annotations

import argparse
import gc
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mmb.features import Segment, pooled, save_array
from mmb.frozen import DEPTHS, Frozen
from mmb.io import log, read, reserve, rows, save, sha256, write_rows

from .encoders import NAMES, Reference


@dataclass(frozen=True)
class NativeClock:
    first: int = 600
    stride: int = 960
    minimum: int = 1200

    def centers(self, samples, device="cpu"):
        count = 1 + (samples - self.minimum) // self.stride
        return self.first + self.stride * torch.arange(count, device=device)


class NativeWhistle(nn.Module):
    name = "openwhistle44"
    axis = NativeClock()

    def __init__(self, encoder):
        super().__init__()
        if encoder.name != "openwhistle":
            raise ValueError("wrong encoder")
        self.encoder = encoder
        self.checksums = encoder.checksums
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x, first, stop):
        net = self.encoder
        net.layers.clear()
        net.whistle(x, first, stop)
        y = torch.stack([net.layers[i] for i in DEPTHS], 1)
        net.layers.clear()
        if y.shape != (len(x), len(DEPTHS), len(self.axis.centers(x.shape[1])), 768):
            raise ValueError("native grid")
        return y


def validate(view, checksum):
    if sha256(view / "pack.json") != checksum:
        raise ValueError("changed view")
    lock = read(view / "pack.json")
    files = dict(
        lock["files"], **{"samples.jsonl": lock["samples"], "native.jsonl": lock["native"]}
    )
    for name, expected in files.items():
        if Path(name).name != name or sha256(view / name) != expected:
            raise ValueError("invalid view content")
    return lock


def emit(net, view, dest, *, species=False):
    start = time.monotonic()
    rate = 44100 if isinstance(net, NativeWhistle) else 16000
    path = "species.f32" if species else f"audio{rate}.f32"
    pcm = np.memmap(view / path, mode="r", dtype="<f4")
    if species:
        if rate != 44100:
            raise ValueError("use the common species feature extractor at 16 kHz")
        records = list(rows(view / "native.jsonl"))
        segments = [Segment(r["start"], r["n"]) for r in records]
        if len(records) != len({r["id"] for r in records}):
            raise ValueError("repeated species ID")
    else:
        segments = [Segment(*r[str(rate)]) for r in rows(view / "samples.jsonl")]
        if len(segments) != read(view / "pack.json")["unique"]:
            raise ValueError("incomplete example list")
    dest.mkdir(parents=True, exist_ok=False)
    reserve(dest, len(segments) * 4 * 768 * 4)
    log("whistle_start", model=net.name, rate=rate, examples=len(segments), species=species)
    data, fallback = pooled(
        net, pcm, segments, rate * 3, batch_size=64, normalize=False, min_fallback=species
    )
    if data.shape != (len(segments), 4, 768) or np.std(data[:1000], axis=0).mean() < 1e-9:
        raise ValueError("invalid or invariant embeddings")
    digest = save_array(dest / "features.npy", data)
    receipt = dict(
        model=net.name,
        task="species" if species else "whistle",
        rate=rate,
        depths=list(DEPTHS),
        pack=sha256(view / "pack.json"),
        features=digest,
        shape=list(data.shape),
        axis=vars(net.axis),
        files=net.checksums,
        fallback=np.flatnonzero(fallback).tolist(),
        seconds=time.monotonic() - start,
    )
    if species:
        index = (dict(id=r["id"], start=i, stop=i + 1) for i, r in enumerate(records))
        receipt.update(index_sha=write_rows(dest / "index.jsonl", index), features_sha=digest)
    save(dest / "receipt.json", receipt)
    log(
        "whistle_end",
        model=net.name,
        species=species,
        seconds=receipt["seconds"],
        fallback=int(fallback.sum()),
        free=reserve(dest),
    )
    return sha256(dest / "receipt.json")


def main():
    base = read(Path(__file__).parents[1] / "protocol.json")["frozen_public_set"]
    names = [*base, *NAMES, NativeWhistle.name]
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("view", type=Path)
    p.add_argument("sha")
    p.add_argument("--names", nargs="+", choices=names, default=names)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise ValueError("single GPU expected")
    lock = validate(args.view, args.sha)
    out = Path(os.environ["MMB_OUT"])
    log(
        "whistle_plan",
        models=args.names,
        count=lock["unique"],
        torch=torch.__version__,
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        free=reserve(out, len(args.names) * lock["unique"] * 4 * 768 * 4),
    )
    checked, failed = {}, []
    for name in args.names:
        net = None
        try:
            if name in base:
                net = Frozen(args.root, name)
            elif name == NativeWhistle.name:
                net = NativeWhistle(Reference(args.root, args.root / "v4", "openwhistle"))
            else:
                net = Reference(args.root, args.root / "v4", name)
            net.cuda().eval()
            checked[name] = emit(net, args.view, out / name)
            save(out / "whistle_features.json", checked)
            if name == NativeWhistle.name and lock["species"] is not None:
                checked["species/" + name] = emit(
                    net, args.view, out / "species" / name, species=True
                )
                save(out / "whistle_features.json", checked)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            log("whistle_failure", name=name, errors=len(failed))
        finally:
            del net
            gc.collect()
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError("retry only failed models " + str(failed))
    log("whistle_verified", stages=len(checked), errors=0)


if __name__ == "__main__":
    main()
