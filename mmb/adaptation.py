"""Internal-only out-of-day comparisons. The source-transfer head stays locked."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .catalogue import TYPES, SEEDS, choose_threshold, confusion, paired_linear, restore
from .field_metrics import NS, load_field
from .owner import owner
from .io import log, read, reserve, rows, save, sha256

STEPS = 200


def design(days):
    """Distinct training subsets can be reused only when their members are identical."""
    ordered = tuple(sorted(set(days)))
    if len(ordered) != owner()["days"]:
        raise ValueError("unexpected number of independent field groups")
    folds = {}
    for held in ordered:
        allowed = tuple(k for k in ordered if k != held)
        splits = [tuple(k for j, k in enumerate(allowed) if j % 3 != f) for f in range(3)]
        if any(sum(d not in s for s in splits) != 1 for d in allowed):
            raise ValueError("inner folds are not a partition")
        folds[held] = (allowed, splits)
    fits = sorted(set(g for pool, inner in folds.values() for g in (pool, *inner)))
    loo = sorted(set(tuple(k for k in subset if k != d) for subset in fits for d in subset))
    return folds, fits, loo


class Cohort:
    def __init__(self, folder, truth, device):
        self.devices = device
        times, prompts, rec = load_field(folder, truth)
        self.times, self.prompts = times, prompts
        if (sha256(folder/"time.npy") != rec["step_features"] or
                sha256(folder/"prompts.npy") != rec["prompt_features"]):
            raise ValueError("features changed")
        self.time = torch.from_numpy(np.load(folder/"time.npy", allow_pickle=False)).to(device)
        self.prompt = torch.from_numpy(np.load(folder/"prompts.npy", allow_pickle=False)).to(device)
        self.noise, self.calls = defaultdict(list), defaultdict(list)
        self.file_days = []
        self.step_days = np.full(len(self.time), "", dtype="<U10")
        self.prompt_days = np.full(len(self.prompt), "", dtype="<U10")
        self.masks = np.zeros((len(self.time), 4), dtype=np.int64)
        for item in times:
            ref = truth[item["id"]]
            day = ref["group"]
            self.file_days.append(day)
            self.masks[item["start"]:item["stop"]] = item["mask"]
            self.step_days[item["start"]:item["clean_stop"]] = day
            for j in range(item["clean_stop"]-item["stop"]):
                if not any(e["start"] < (j+1)*NS and e["end"] > j*NS for e in ref["events"]):
                    self.noise[day].append(item["stop"]+j)
        for p in prompts:
            ref = truth[p["id"]]
            day = ref["group"]
            self.prompt_days[p["first"]:p["stop"]] = day
            if p["kind"] == "event":
                e = ref["events"][p["indices"][0]]
                if e["usable"]:
                    self.calls[day].append((p["first"], p["stop"], TYPES.index(e["label"])))
        if (sum(map(len, self.calls.values())) != owner()["usable"] or
                np.any(self.step_days == "") or np.any(self.prompt_days == "")):
            raise ValueError("field training coverage")
        self.folds, self.fits, self.loo = design(self.file_days)
        self.total = self.masks.sum(1)
        self.pos = self.masks[:, 1:].sum(1)
        self.training = torch.cat((self.prompt, self.time))
        self.support = {}
        for days in self.loo + self.fits:
            events = self.events(days)
            if not len(events) or not any(self.noise[d] for d in days):
                raise ValueError("no positive or clean background")
            self.support["|".join(days)] = dict(calls=np.bincount(events[:, 2], minlength=11).tolist(),
                                                noise=[len(self.noise[d]) for d in days])

    def events(self, days):
        return np.array([e for day in days for e in self.calls[day]], dtype=np.int64).reshape(-1, 3)

    def schedule(self, subset, seed, steps=STEPS):
        """Uniform unambiguous event then one window. Uniform clean day then second."""
        rng = np.random.default_rng(seed)
        events = self.events(subset)
        noise_days = [day for day in subset if self.noise[day]]
        ids = np.empty((steps, 64), np.int64)
        labels = np.full_like(ids, 11)
        start, stop, label = events[rng.integers(len(events), size=(steps, 32))].transpose(2, 0, 1)
        ids[:, :32] = rng.integers(start, stop)
        labels[:, :32] = label
        noise = rng.integers(len(noise_days), size=(steps, 32))
        for i, day in enumerate(noise_days):
            mask = noise == i
            ids[:, 32:][mask] = rng.choice(self.noise[day], size=mask.sum()) + len(self.prompt)
        if (not np.isin(self.prompt_days[ids[:, :32]], subset).all() or
                not np.isin(self.step_days[ids[:, 32:]-len(self.prompt)], subset).all()):
            raise ValueError("supervised exposure outside training set")
        return ids, labels


def batched(data, subsets, seed, source=None, step_count=STEPS, pack=10):
    """One independent AdamW state per head. No reduction over subsets or depths."""
    x = data.training
    count, width = x.shape[1:]
    heads = {}
    last = time.monotonic()
    for a in range(0, len(subsets), pack):
        subset = subsets[a:a+pack]
        n = len(subset)
        work = [data.schedule(days, seed, step_count) for days in subset]
        schedules = [hashlib.sha256(ids.tobytes()+y.tobytes()).hexdigest() for ids, y in work]
        ids, labels = [torch.as_tensor(np.stack(v, 1), device=x.device) for v in zip(*work)]
        if source is None:
            w, b = paired_linear(width, n * count, seed, x.device)
        else:
            w = torch.nn.Parameter(torch.as_tensor(source[0], device=x.device).repeat(n, 1, 1))
            b = torch.nn.Parameter(torch.as_tensor(source[1], device=x.device)[:, None].repeat(n, 1, 1))
        opt = torch.optim.AdamW([w, b], lr=.001, weight_decay=.01)
        target = labels[:, :, None].expand(-1, -1, count, -1).reshape(step_count, -1)
        for i in range(step_count):
            opt.zero_grad(set_to_none=True)
            batch = x[ids[i]].transpose(1, 2).reshape(n*count, 64, width)
            z = torch.baddbmm(b, batch, w).reshape(-1, 12)
            loss = F.cross_entropy(z, target[i], reduction="sum") / 64
            loss.backward()
            opt.step()
        if not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise FloatingPointError("invalid adaptation")
        for j, days in enumerate(subset):
            idx = slice(j*count, (j+1)*count)
            heads[days] = (w.detach()[idx], b.detach()[idx, 0], schedules[j])
        if time.monotonic()-last > 55:
            log("fit_progress", seed=seed, completed=len(heads), total=len(subsets))
            last = time.monotonic()
    return heads


@torch.no_grad()
def select_depth(data, heads, days):
    """Pooled predictions for the presented K classes, with one held-out day per fit."""
    pred, true = [], []
    for held in days:
        subset = tuple(k for k in days if k != held)
        events = data.events([held])
        if not len(events):
            continue
        weight, bias, _ = heads[subset]
        n = events[:, 1]-events[:, 0]
        ix = np.concatenate([np.arange(first, last) for first, last, _ in events])
        features = data.prompt[ix].transpose(0, 1)
        p = torch.baddbmm(bias[:, None], features, weight).softmax(-1).cpu().numpy()
        agg = np.add.reduceat(p, np.r_[0, n.cumsum()[:-1]], axis=1, dtype=np.float64)
        pred.append(agg[:, :, :11].argmax(-1))
        true.append(events[:, 2])
    target = np.concatenate(true)
    scores = []
    for choice in np.concatenate(pred, axis=1):
        cm = confusion(target, choice, 11)
        supported = cm.sum(1) > 0
        scores.append(float(np.mean((2*cm.diagonal()[supported])/(cm.sum(1)+cm.sum(0))[supported])))
    return max(range(len(scores)), key=lambda i: (scores[i], i)), scores


@torch.no_grad()
def evaluate(features, ix, head, depth):
    w, b, _ = head
    z = features[ix, depth] @ w[depth]+b[depth]
    return z.cpu().numpy(), z.softmax(-1).cpu().numpy()


def predict(data, heads, choices, seed, out, models):
    steps = np.full((len(data.time), 12), np.nan, np.float32)
    cuts = np.full((len(data.prompt), 12), np.nan, np.float32)
    psteps, pcuts = steps.copy(), cuts.copy()
    folds = {}
    inner_outputs, snapshots = {}, {}
    limits = {}
    for day, (train, inner) in data.folds.items():
        dev = np.full(len(steps), np.nan)
        inner_meta = []
        for k, subset in enumerate(inner):
            held = sorted(set(train)-set(subset))
            ix = np.flatnonzero(np.isin(data.step_days, held) & (data.total > 0))
            depth = choices[subset][0]
            if np.any(np.isfinite(dev[ix])) or day in subset or day in held:
                raise ValueError("overlapping test and threshold sets")
            _, p = evaluate(data.time, ix, heads[subset], depth)
            dev[ix] = 1-p[:, 11].astype(np.float64)
            inner_meta.append(dict(train=subset, eval=held, depth_index=depth, schedule=heads[subset][2]))
        ix = np.flatnonzero(np.isin(data.step_days, train) & (data.total > 0))
        if not np.isfinite(dev[ix]).all() or np.isfinite(dev).sum() != len(ix):
            raise ValueError("incomplete calibration")
        selected = choose_threshold(dev[ix], data.pos[ix], data.total[ix])
        limits[day] = selected["threshold"]
        inner_outputs[day] = dev
        depth = choices[train][0]
        # An external day is read from exactly one model and one inner calibration.
        a = np.flatnonzero(data.step_days == day)
        b = np.flatnonzero(data.prompt_days == day)
        steps[a], psteps[a] = evaluate(data.time, a, heads[train], depth)
        cuts[b], pcuts[b] = evaluate(data.prompt, b, heads[train], depth)
        w, bias, digest = heads[train]
        snapshots[day+"_w"] = w[depth].cpu().numpy()
        snapshots[day+"_b"] = bias[depth].cpu().numpy()
        folds[day] = dict(train=train, calibration=selected, depth_index=depth, schedule=digest,
                          inner=inner_meta, observed_steps=len(a), windows=len(b))
    if not all(np.isfinite(x).all() for x in (steps, cuts, psteps, pcuts)):
        raise ValueError("missing outer predictions")
    out.mkdir(exist_ok=True, parents=True)
    models.mkdir(exist_ok=True, parents=True)
    state = models/f"{seed}.npz"
    np.savez(state, **snapshots)
    dev = out/f"calibration-{seed}.npz"
    np.savez(dev, **inner_outputs)
    dest = out/f"{seed}.npz"
    np.savez(dest, seed=seed, threshold=[limits[d] for d in data.file_days],
             time_logits=steps, time_probs=psteps, prompt_logits=cuts, prompt_probs=pcuts)
    save(out/f"folds-{seed}.json", dict(folds=folds, steps=STEPS, seed=seed, checkpoint=sha256(state),
                                       calibration=sha256(dev), predictions=sha256(dest)))
    return sha256(dest)


def probe(data, out):
    # The CPU timing probe runs the actual field-head shape, on training subsets only.
    info = []
    batched(data, data.loo[:2], 5, step_count=3)
    for n in (1, 2):
        torch.set_num_threads(n)
        start = time.monotonic()
        pool = data.loo[:6]
        multi = batched(data, pool, 5, step_count=40, pack=6)
        elapsed = time.monotonic()-start
        one = batched(data, pool[:1], 5, step_count=40)
        delta = max(float((a-b).abs().max()) for a, b in zip(multi[pool[0]][:2], one[pool[0]][:2]))
        if delta > 1e-5:
            raise ValueError("vectorized update changed independent fit")
        info.append(dict(intra=torch.get_num_threads(), inter=torch.get_num_interop_threads(),
                         elapsed=elapsed, max_diff=delta))
        log("throughput", **info[-1])
    save(out/"probe.json", info)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    limits = {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    log("field_env", device=args.device, intra=torch.get_num_threads(), inter=torch.get_num_interop_threads(),
        limits=limits, version=torch.__version__)
    path = args.roles/"field.jsonl"
    if sha256(path) != read(args.roles/"roles.json")["field"]:
        raise ValueError("role checksum")
    truth = {r["id"]: r for r in rows(path)}
    receipt = read(args.base/"transfer.json")
    for name in args.models or receipt:
        source = args.base/name/"source"
        folder = args.base/name/"field"
        if (sha256(folder/"predicted.json") != receipt[name]["field"] or
                sha256(source/"trained.json") != receipt[name]["source"]):
            raise ValueError("changed source run")
        data = Cohort(folder, truth, args.device)
        if args.probe:
            probe(data, args.out)
            return
        out = args.out/name
        reserve(args.out, 128*2**20)
        save(out/"support.json", dict(folds=data.folds, support=data.support))
        log("folds", model=name, fits=len(data.fits), selectors=len(data.loo))
        results = {mode: dict(seeds={}, mode=mode, reference=receipt[name]) for mode in ("B", "C")}
        for seed in SEEDS:
            start = time.monotonic()
            info, w, b = restore(source, seed)
            check = [max((r for r in info["history"] if r["depth"] == d),
                         key=lambda r: (r["dev"], -r["step"])) for d in sorted({r["depth"] for r in info["history"]})]
            with np.load(source/str(seed)/"catalogue.npz", allow_pickle=False) as f:
                if [r["step"] for r in check] != f["steps"].tolist():
                    raise ValueError("wrong source checkpoint for a depth")
            loo = batched(data, data.loo, seed, pack=args.pack)
            choices = {s: select_depth(data, loo, s) for s in data.fits}
            save(out/f"depths-{seed}.json", [dict(days=s, selected=k, presented_f1=v)
                                             for s, (k, v) in choices.items()])
            del loo
            random = batched(data, data.fits, seed, pack=args.pack)
            warm = batched(data, data.fits, seed, source=(w, b), pack=args.pack)
            if any(random[k][2] != warm[k][2] for k in data.fits):
                raise ValueError("unpaired adaptation")
            for mode, heads in (("B", random), ("C", warm)):
                results[mode]["seeds"][str(seed)] = predict(data, heads, choices, seed, out/mode,
                                                            args.checkpoints/name/mode)
            log("adapted", model=name, seed=seed, seconds=time.monotonic()-start)
        for mode in results:
            save(out/mode/"predicted.json", results[mode])
        del data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("roles", "base", "out", "checkpoints"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--pack", type=int, default=10)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--probe", action="store_true")
    run(ap.parse_args())
