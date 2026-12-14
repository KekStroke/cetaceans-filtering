"""Apply a locked source classifier to time bins and isolated prompts."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .catalogue import SEEDS, restore, source_heads
from .features import Inputs, Segment, clip_windows, extract, pooled, save_array
from .frozen import Frozen
from .io import log, read, reserve, rows, save, sha256, write_rows

NS = 10**9
BIN = 100_000_000
RATE = 16000


def centered(record, first_ns, end_ns):
    """Middle of the observed bin, including a partially observed final bin."""
    at = round((first_ns + end_ns) * RATE / (2*NS))
    left, right = at-RATE//2, at+RATE//2
    start, end = max(0, left), min(record["samples"], right)
    return Segment(record["offset"]+start, end-start, start-left)


def field_inputs(audio, route):
    spans, index = [], []
    for r in audio.records("field"):
        duration = route[r["id"]]["duration_ns"]
        start = len(spans)
        for a in range(0, duration, BIN):
            spans.append(centered(r, a, min(a+BIN, duration)))
        end = len(spans)
        # Integer-second crops for the two field-only adaptation controls.
        for k in range(duration//NS):
            spans.append(Segment(r["offset"] + k*RATE, RATE))
        index.append(dict(id=r["id"], start=start, stop=end, clean_stop=len(spans), duration=duration))
    return spans, index


def prompt_inputs(root):
    meta = read(root/"strict.json")
    if any(sha256(root/f) != digest for f, digest in meta["hashes"].items()):
        raise ValueError("prompt checksum")
    pcm = np.memmap(root/"strict.f32", mode="r", dtype="<f4")
    spans, index = [], []
    for r in rows(root/"strict.jsonl"):
        a = len(spans)
        spans.extend(clip_windows(r["offset"], r["samples"]))
        index.append(dict(r, first=a, stop=len(spans)))
    return pcm, spans, index


def apply_field(net, audio, route_dir, strict, heads, out):
    results = [restore(heads, s) for s in SEEDS]
    route_meta = read(route_dir/"route.json")
    if (sha256(route_dir/"route.jsonl") != route_meta["route"]
            or sha256(audio.root/"audio.json") != route_meta["base"]):
        raise ValueError("route checksum")
    route = {r["id"]: r for r in rows(route_dir/"route.jsonl") if r["task"] == "field"}
    spans, index = field_inputs(audio, route)
    wave, cuts, prompts = prompt_inputs(strict)
    if any(list(map(tuple, r["prompts"])) != [(p["start"], p["end"]) for p in prompts
           if p["id"] == r["id"] and p["kind"] == "event"] for r in audio.records("field")):
        raise ValueError("prompt pairing")
    if len(index) != len(route):
        raise ValueError("field coverage")
    out.mkdir(parents=True, exist_ok=True)
    reserve(out, (len(spans)+len(cuts))*4*768*4 + 100*2**20)
    log("field_start", model=net.name, segments=len(spans), cuts=len(cuts))
    steps, empty_steps = pooled(net, audio.pcm, spans, RATE)
    windows, empty_windows = pooled(net, wave, cuts, RATE)
    record = dict(model=net.name, heads_sha=sha256(heads/"trained.json"),
                  steps=write_rows(out/"time.jsonl", index), prompts=write_rows(out/"prompts.jsonl", prompts),
                  no_center_steps=np.flatnonzero(empty_steps).tolist(),
                  no_center_prompts=np.flatnonzero(empty_windows).tolist(),
                  step_features=save_array(out/"time.npy", steps),
                  prompt_features=save_array(out/"prompts.npy", windows), seeds={})
    for seed, (info, weights, biases) in zip(SEEDS, results):
        i = info["selected"]
        path = out/(str(seed)+".npz")
        with torch.no_grad():
            w = torch.from_numpy(weights[i]).cuda()
            b = torch.from_numpy(biases[i]).cuda()

            def arrays(x):
                z = torch.from_numpy(x[:, i]).contiguous().cuda() @ w + b
                return z.cpu().numpy(), z.softmax(-1).cpu().numpy()

            z_time, p_time = arrays(steps)
            z_prompt, p_prompt = arrays(windows)
        if not np.isfinite(p_time).all() or not np.isfinite(p_prompt).all():
            raise ValueError("invalid field predictions")
        np.savez(path, time_logits=z_time, time_probs=p_time, prompt_logits=z_prompt,
                 prompt_probs=p_prompt, threshold=info["calibration"]["threshold"],
                 seed=seed, depth=info["depth"], step=info["step"])
        record["seeds"][str(seed)] = sha256(path)
    save(out/"predicted.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    for k in ("local", "route", "strict", "out", "models", "verified"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--reuse-source", type=Path, help="Apply already locked catalogue heads")
    args = parser.parse_args()
    protocol = read(Path(__file__).with_name("protocol.json"))
    if tuple(protocol["head_seeds"]) != SEEDS:
        raise ValueError("head seeds")
    probe = read(args.verified)["results"]
    audio = Inputs(os.environ["MMB_AUDIO"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    receipt = {}
    for name in args.names or protocol["frozen_public_set"]:
        start = time.monotonic()
        if name not in probe:
            raise ValueError("unverified model")
        net = Frozen(args.local, name).cuda()
        if net.checksums != probe[name]["files"]:
            raise ValueError("model checksum")
        dest = args.out/name
        features = args.local/"catalogue"/name
        features.mkdir(exist_ok=True, parents=True)
        if args.reuse_source:
            prev = args.reuse_source/name/"source"
            if sha256(prev/"trained.json") != read(args.reuse_source/"transfer.json")[name]["source"]:
                raise ValueError("invalid source receipt")
            shutil.copytree(prev, dest/"source")
        else:
            extract(net, audio, "clips", features)
            source_heads(audio.root, features, dest/"source", protocol["depths"])
        for seed in SEEDS:
            dst = args.models / name / str(seed)
            dst.mkdir(exist_ok=True, parents=True)
            for f in ("lock.json", "catalogue.npz"):
                src = dest/"source"/str(seed)/f
                shutil.copyfile(src, dst/f)
                if sha256(dst/f) != sha256(src):
                    raise IOError("catalogue checkpoint copy")
        # No access to field labels. Every source seed is locked before the first field call.
        apply_field(net, audio, args.route, args.strict, dest/"source", dest/"field")
        receipt[name] = dict(source=sha256(dest/"source/trained.json"),
                             field=sha256(dest/"field/predicted.json"), seconds=time.monotonic()-start)
        save(args.out/"transfer.json", receipt)
        log("transfer_end", model=name, seconds=receipt[name]["seconds"])
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
