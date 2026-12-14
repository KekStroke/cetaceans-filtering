"""Acceptance probes on impulses, a shifted copy and source-side audio only."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .frozen import NAMES, Frozen, valid_mask
from .io import log, rows, save


def source_audio(root):
    meta = {r["id"]: r for r in rows(root/"inputs.jsonl")}
    wave = np.memmap(root/"mono16.f32", mode="r", dtype="<f4")
    pair = [meta[v["id"]] for v in rows(root / "source.jsonl")
            if v["task"] == "clicks" and v.get("role") == "train"]
    sample = max(pair, key=lambda v: v["samples"])
    i = sample["offset"]
    if sample["samples"] < 48000:
        raise ValueError("no long source example")
    return torch.from_numpy(wave[i:i+48000].copy()), sample["id"]


@torch.no_grad()
def probe(net, source):
    axis = net.axis
    output = dict(files=net.checksums, axis=vars(axis), n_parameters=sum(
        t.numel() for t in net.net.parameters()), test_lengths={})
    for n in (16000, 40000, 48000):
        wave = source[:n].repeat(2, 1)
        wave[1, 457:] = 0
        left = torch.zeros(2, dtype=torch.long, device=wave.device)
        right = torch.tensor([n, 457], device=wave.device)
        y = net(wave, left, right)
        centers = axis.centers(n, y.device)
        mask, fallback = valid_mask(centers, left, right)
        if not y.isfinite().all() or not mask[0].all() or not mask[1].any():
            raise ValueError("nonfinite output or invalid mask")
        separate = net(wave[:1])
        err = float((y[0] - separate[0]).abs().max())
        if not torch.allclose(y[0], separate[0], rtol=2e-3, atol=3e-3):
            raise ValueError(f"batch dependence {err}")
        output["test_lengths"][n] = dict(shape=list(y.shape), centers=centers.tolist(),
                                         valid=mask.sum(1).tolist(), fallback=fallback.tolist(),
                                         maximum_batch_difference=err)
    name = net.name
    if name.startswith("ssast") or name.endswith("beats"):
        bank = net.net.fbank if name.startswith("ssast") else net.fbank
        x = torch.stack([source, torch.randn_like(source) * .1])
        ref = torch.stack([bank.reference(v) for v in x])
        delta = (bank(x) - ref).abs()
        output["kaldi_max"] = float(delta.max())
        if delta.max() > 2e-4:
            raise ValueError(f"Kaldi parity: {delta.max()}")
    if name in ("hubert", "wav2vec2", "aves"):
        layer = net.net.feature_extractor
    elif name.startswith("ssast"):
        layer = net.net.proj
    elif name == "dasheng":
        layer = net.net.encoder.patch_embed
    else:
        layer = net.net.patch_embedding
    impulse = torch.zeros(3, 40000, device=source.device)
    offset = axis.first + 4 * axis.stride
    impulse[1, offset] = impulse[2, offset + axis.stride] = 1
    raw = []
    hook = layer.register_forward_hook(lambda mod, args, out: raw.append(out))
    y = net(impulse)
    hook.remove()
    v = raw[0]
    v = v[0] if isinstance(v, tuple) else v
    if name.endswith("beats"):
        v = v.transpose(2, 3)
    elif name == "aves":
        v = v.transpose(1, 2)
    power = (v[1:] - v[:1]).flatten(1, -2).square().mean(1)
    peaks = power.argmax(1).tolist()
    if peaks != [4, 5] or not (power.amax(1) > 0).all() or not torch.isfinite(y).all():
        raise ValueError(f"shift check {peaks} {v.shape}")
    output.update(shift_peaks=peaks, measured_shift_samples=axis.stride*(peaks[1]-peaks[0]),
                  frontend=list(v.shape), layer_distance=(y[1]-y[2]).square().mean((1, 2)).tolist())
    if min(output["layer_distance"]) <= 0:
        raise ValueError("shift did not affect an encoder layer")
    large = source[:16000].repeat(128, 1)
    for _ in range(2):
        net(large)
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(8):
        net(large)
    torch.cuda.synchronize()
    output["examples_per_second"] = 1024 / (time.monotonic()-start)
    output["max_memory"] = torch.cuda.max_memory_allocated()
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    torch.manual_seed(2027)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wave, sample = source_audio(Path(os.environ["MMB_AUDIO"]))
    wave = wave.cuda()
    report = dict(source_id=sample, results={}, errors={})
    log("probe", device=torch.cuda.get_device_name(), torch=torch.__version__)
    for name in args.names or NAMES:
        net = None
        try:
            torch.cuda.reset_peak_memory_stats()
            net = Frozen(args.root, name).cuda()
            r = probe(net, wave)
            report["results"][name] = r
            log("pass", model=name, shift=r["shift_peaks"], hz=r["examples_per_second"],
                peak=r["max_memory"], kaldi=r.get("kaldi_max"))
        except Exception as e:
            report["errors"][name] = traceback.format_exc()[-3500:]
            log("error", model=name, error=type(e).__name__, message=str(e)[:470])
        finally:
            del net
            gc.collect()
            torch.cuda.empty_cache()
        save(args.out/"probe.json", report)
    log("probe_end", verified=len(report["results"]), errors=list(report["errors"]))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
