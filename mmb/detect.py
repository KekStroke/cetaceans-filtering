"""Train and lock click heads without target labels. Only full-file sensitivity here.

With no confirmed dense annotation spans these are exploratory detectors. The point
recall scorer and conditional full-file analysis are intentionally distinct.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .clickdata import Nodes, encode, routes, source_split
from .events import TOLERANCES, calibrate, ceilings, logit_threshold, match_detail, peaks, radius
from .features import Inputs
from .frozen import DEPTHS, Frozen
from .head import ClickHead
from .io import log, read, reserve, save, sha256

MODE = "exploratory_full_file_negatives"
EPOCHS = 20


def make_head(data, seed):
    torch.manual_seed(seed)
    model = ClickHead(data.bank.x.shape[-1], native=data.native).to(data.bank.x.device)
    return model


def criterion(data, model, batch, depth, weight):
    logits, targets, valid = data.forward(model, batch, depth)
    values = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight, reduction="none")
    return (values * valid).sum(), valid.sum()


def candidate(data, split, seed, depth, label):
    start = last = time.monotonic()
    device = data.bank.x.device
    pos_weight = data.weight(split["train"])
    weight = torch.tensor(float(pos_weight), device=device)
    train = data.indices(split["train"])
    dev = data.indices(split["dev"])
    model = make_head(data, seed)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history, state, best = [], None, None
    order_hash = hashlib.sha256()
    for epoch in range(1, EPOCHS+1):
        model.train()
        order = train[torch.randperm(len(train), generator=rng)]
        order_hash.update(order.numpy().astype("<i8", copy=False))
        train_sum = torch.zeros(2, device=device, dtype=torch.float64)
        for batch in order.split(16):
            opt.zero_grad(set_to_none=True)
            total, count = criterion(data, model, batch, depth, weight)
            (total / count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            train_sum[0] += total.detach()
            train_sum[1] += count
        model.eval()
        with torch.no_grad():
            dev_sum = torch.zeros(2, device=device, dtype=torch.float64)
            for batch in dev.split(96):
                total, count = criterion(data, model, batch, depth, weight)
                dev_sum[0] += total
                dev_sum[1] += count
        train_loss, val = (float(a[0]/a[1]) for a in (train_sum, dev_sum))
        if not np.isfinite(train_loss + val):
            raise FloatingPointError(label)
        history.append(dict(epoch=epoch, train=train_loss, dev=val))
        if best is None or val < best["dev"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = history[-1]
        if epoch == EPOCHS or time.monotonic()-last >= 55:
            last = time.monotonic()
            log("fit", split=label, seed=seed, native=data.native, depth=depth, epoch=epoch,
                seconds=last-start, updates=epoch*((len(train)+15)//16), val=val)
    summary = dict(seed=seed, best=best, history=history, pos_weight=pos_weight,
                   depth=depth, order=order_hash.hexdigest(), seconds=time.monotonic()-start)
    return summary, state


def candidates(data, raw, labels, r):
    for name, score in raw.items():
        t = data.times[name]
        keep = peaks(t, score, r)
        yield t[keep], score[keep], labels[name]


def diagnostic(data, raw, labels, r, point, bound):
    if point is None or bound[2] == 0:
        return None
    counts = np.zeros(4, np.int64)
    for t, z, ref in candidates(data, raw, labels, r):
        pred = t[z.astype(np.float64) >= logit_threshold(point["threshold"])]
        counts += match_detail(pred, ref, 20_000_000)
    tp, fp, fn, dup = map(int, counts)
    precision = tp/(tp+fp) if tp+fp else None
    fraction = tp/int(bound[2])
    return dict(tp=tp, fp=fp, fn=fn, dup=dup, precision=precision, fraction=fraction,
                passed=precision is not None and precision >= .5 and fraction >= .8)


def save_logits(path, raw):
    reserve(path.parent, sum(a.nbytes for a in raw.values()))
    stage = path.with_suffix(".part")
    with stage.open("wb") as stream:
        np.savez(stream, **raw)
    os.replace(stage, path)
    return sha256(path)


def bounds(data, split, labels, r):
    result = {}
    for tol in TOLERANCES:
        result[str(tol)] = np.sum([
            ceilings(data.times[k], labels[k], tol, r) for k in split["dev"]
        ], axis=0).tolist()
    return result


def lock(data, split, labels, model_dir, out, state, fit, r, upper):
    depth, seed = fit["depth"], fit["seed"]
    head = ("native" if data.native else "common") + str(depth)
    folder = model_dir/head
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"head.pt"
    torch.save(state, path)
    model = make_head(data, seed)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    saved = {k: model_key for k, model_key in fit.items() if k != "history"}
    saved.update(native=data.native, weights=sha256(path), radius=r, scope=MODE)
    root = out/head
    root.mkdir(parents=True, exist_ok=True)
    saved["tuning"] = {}
    for role in ("dev", "calibration"):
        raw = data.predict(model, depth, split[role])
        saved[role+"_sha"] = save_logits(root / (role+".npz"), raw)
        if role == "dev":
            dev = raw
        else:
            for value in sorted({0, r}):
                saved["tuning"][str(value)] = calibrate(candidates(data, raw, labels, value))
    saved["gate"] = diagnostic(data, dev, labels, r, saved["tuning"][str(r)]["p50"],
                               upper[str(20_000_000)])
    save(root/"lock.json", saved)
    save(folder/"lock.json", saved)
    return saved


def select(pair, split, labels, model_dir, out, seed, r, upper, label):
    """Four common depths, then native at the selected depth and fixed midpoint."""
    reserve(out, 2**29)
    common, native = pair
    history = {}
    shared_order = None
    chosen, middle = None, len(DEPTHS)//2-1
    for i in range(len(DEPTHS)):
        fit, state = candidate(common, split, seed, i, label)
        if shared_order is not None and shared_order != fit["order"]:
            raise ValueError("different batches across depths")
        shared_order = fit["order"]
        history["common"+str(i)] = fit
        if i == middle:
            mid_fit, mid_state = fit, state
        if chosen is None or fit["best"]["dev"] <= chosen["best"]["dev"]:
            chosen, chosen_state = fit, state
    picks = {middle: (mid_fit, mid_state), chosen["depth"]: (chosen, chosen_state)}
    locks = {}
    for i, (fit, state) in picks.items():
        locks["common"+str(i)] = lock(common, split, labels, model_dir, out, state, fit, r, upper[0])
        alt, alt_state = candidate(native, split, seed, i, label)
        if shared_order != alt["order"]:
            raise ValueError("different native batches")
        history["native"+str(i)] = alt
        locks["native"+str(i)] = lock(native, split, labels, model_dir, out, alt_state, alt, r, upper[1])
    save(out/"search.json", history)
    result = dict(seed=seed, selected=chosen["depth"], fixed=middle, heads=locks,
                  history_sha=sha256(out/"search.json"), status=MODE)
    save(out/"selected.json", result)
    log("selected", rotation=label, seed=seed, depth=chosen["depth"], order=shared_order)
    return result


def gate(summaries):
    results = [s["heads"]["common"+str(s["selected"])]["gate"] for s in summaries]
    if len(summaries) != 3 or any(a is None for a in results):
        return "incomplete"
    return "pass" if sum(r["passed"] for r in results) >= 2 else "below_target"


def train(net, audio, records, labels, snapshots, out, args, plan):
    # Do not even encode target-only audio during fitting.
    source_rows = [r for r in records if r["id"] in labels]
    bank = encode(net, audio, source_rows)
    pair = [Nodes(bank, labels, v) for v in (False, True)]
    result = dict(model=net.name, axis=bank.axis, scope=MODE,
                  depth_index=list(DEPTHS), files=net.checksums, trained={},
                  route=sha256(args.route/"route.jsonl"),
                  sources=sha256(audio.root/"source.jsonl"), training_records=len(source_rows))
    out.mkdir(parents=True, exist_ok=True)
    for tag in plan:
        source, rotation = tag[0], int(tag[1:])
        split = source_split(records, source, rotation)
        label = net.name + "/" + tag
        t = time.monotonic()
        r = radius(labels[k] for k in split["dev"])
        upper = [bounds(nodes, split, labels, r) for nodes in pair]
        roles = {k: split[k] for k in ("train", "dev", "calibration")}
        save(out/tag/"roles.json", dict(source=source, rotation=rotation, split=roles,
                                         radius=r, ceilings=upper, status=MODE))
        log("rotation", split=label, radius=r, support=upper[0]["20000000"])
        heads = []
        for seed in args.seeds:
            path = out/tag/str(seed)
            path.mkdir(parents=True, exist_ok=True)
            chosen = select(pair, split, labels, snapshots/tag/str(seed), path, seed, r, upper, label)
            heads.append(chosen)
            save(path/"signed.json", dict(selection=sha256(path/"selected.json"),
                                          split=sha256(out/tag/"roles.json")))
        result["trained"][tag] = dict(gate=gate(heads), seeds=args.seeds, seconds=time.monotonic()-t,
            selection_hashes={str(s): sha256(out/tag/str(s)/"selected.json") for s in args.seeds})
        log("rotation_end", split=label, seconds=time.monotonic()-t, gate=gate(heads))
        save(out/"fit.json", result)
    save(out/"fit_complete.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    for a in ("local", "route", "out", "snapshots", "verified"):
        p.add_argument(a, type=Path)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[5, 11, 23])
    p.add_argument("--rotations", nargs="+", default=["W0", "D0"]+[f"W{k}" for k in range(1, 10)])
    p.add_argument("--full-file-sensitivity", action="store_true", required=True)
    args = p.parse_args()
    if len(set(args.rotations)) != len(args.rotations):
        raise ValueError("duplicate rotations")
    protocol = read(Path(__file__).with_name("protocol.json"))
    if not set(args.seeds) <= set(protocol["head_seeds"]):
        raise ValueError("unregistered seed")
    verified = read(args.verified)["results"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log("click_start", device=torch.cuda.get_device_name(), scope=MODE,
        rotations=args.rotations, seeds=args.seeds, models=args.models)
    audio = Inputs(os.environ["MMB_AUDIO"])
    records, labels = routes(args.route, audio)
    summary = {}
    for name in args.models:
        if name not in protocol["frozen_public_set"] or name not in verified:
            raise ValueError("unverified model")
        net = Frozen(args.local, name).cuda()
        if net.checksums != verified[name]["files"]:
            raise ValueError("weights differ")
        result = train(net, audio, records, labels, args.snapshots/name, args.out/name, args, args.rotations)
        summary[name] = result["trained"]
        save(args.out/"training.json", summary)
        del net
        torch.cuda.empty_cache()
    log("fit_complete", models=args.models, memory=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
