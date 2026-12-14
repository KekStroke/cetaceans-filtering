"""Paired catalogue probes for field transfer. Select strictly on source dev."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import time

import numpy as np

from .io import log, read, rows, save, sha256, write_rows

TYPES = [f"K{i}" for i in (1, 4, 5, 7, 10, 12, 13, 14, 17, 21, 27)] + ["noise"]
SEEDS = (5, 11, 23)


def confusion(y, pred, classes):
    if np.any(y < 0) or np.any(pred < 0) or np.any(y >= classes) or np.any(pred >= classes):
        raise ValueError("class index")
    return np.bincount(classes*y + pred, minlength=classes**2).reshape(classes, classes)


def macro(y, pred, classes):
    mat = confusion(y, pred, classes)
    return float(np.mean(2 * mat.diagonal() / np.maximum(mat.sum(0)+mat.sum(1), 1)))


def choose_threshold(score, positives, weights):
    if not (np.isfinite(score).all() and np.all(weights >= positives) and np.all(positives >= 0)
            and positives.sum() > 0 and (weights-positives).sum() > 0):
        raise ValueError("both calibration classes required")
    candidates = []
    for i in range(1, 100):
        active = score >= i/100
        tp, predicted = float(positives[active].sum()), float(weights[active].sum())
        candidates.append((2*tp/(predicted + positives.sum()), i/100))
    f1, threshold = max(candidates)
    return dict(threshold=threshold, f1=float(f1), prevalence=float(positives.sum()/weights.sum()))


def plans(records, seed, updates=2000):
    """Sample label, parent, version and window. One sampled window per draw."""
    rng = np.random.default_rng(seed)
    groups, allowed = {}, [defaultdict(list) for _ in TYPES]
    for r in records:
        if groups.setdefault(r["group"], r["role"]) != r["role"]:
            raise ValueError("recording crossed catalogue roles")
        if r["role"] == "train":
            allowed[TYPES.index(r["label"])][r["parent"]].append((r["start"], r["stop"]))
        elif r["version"] != "original":
            raise ValueError("derived clip outside training")
    if not all(allowed):
        raise ValueError("unsupported catalogue label")
    labels = np.full((updates, 64), 11, dtype=np.int64)
    labels[:, :32] = rng.integers(11, size=(updates, 32))
    windows = np.zeros_like(labels)
    for k, group in enumerate(allowed):
        parents = [group[key] for key in sorted(group)]
        lengths = np.asarray(list(map(len, parents)))
        versions = np.vstack(parents)
        first = np.r_[0, lengths.cumsum()[:-1]]
        mask = labels == k
        ids = rng.integers(len(parents), size=mask.sum())
        start, stop = versions[first[ids] + rng.integers(lengths[ids])].T
        windows[mask] = rng.integers(start, stop)
    return windows, labels


def subsets(records, role):
    group = [r for r in records if r["role"] == role]
    y = np.asarray([TYPES.index(r["label"]) for r in group])
    if len(np.unique(y)) != 12:
        raise ValueError("catalogue support")
    ix = np.concatenate([np.arange(r["start"], r["stop"]) for r in group])
    counts = np.array([r["stop"]-r["start"] for r in group])
    return dict(records=group, y=y, ix=ix, counts=counts, start=np.r_[0, counts.cumsum()[:-1]])


def aggregate(p, subset):
    """Average probabilities, never logits, over windows in a clip."""
    return np.add.reduceat(p, subset["start"], axis=0, dtype=np.float64) / subset["counts"].reshape(
        (-1,) + (1,)*(p.ndim-1))


def paired_linear(width, n, seed, device, classes=12):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    one = nn.Linear(width, classes)
    w = nn.Parameter(one.weight.detach().T.contiguous().repeat(n, 1, 1).to(device))
    b = nn.Parameter(one.bias.detach().repeat(n, 1, 1).to(device))
    return w, b


def logits(x, weight, bias):
    import torch
    return torch.baddbmm(bias, x.transpose(0, 1), weight).transpose(0, 1)


def train(features, records, depths, seed, out, *, updates=2000, every=200):
    import torch
    from torch.nn import functional as F
    start = time.monotonic()
    dev, calibration = (subsets(records, role) for role in ("dev", "calibration"))
    device = features.device
    win, y = plans(records, seed, updates)
    schedule_sha = hashlib.sha256(win.tobytes()+y.tobytes()).hexdigest()
    win, y = torch.from_numpy(win).to(device), torch.from_numpy(y).to(device)
    w, b = paired_linear(features.shape[-1], len(depths), seed, device)
    optimizer = torch.optim.AdamW([w, b], lr=.001, weight_decay=.01)
    best, history = {}, []
    xdev = features[dev["ix"]]
    for step in range(1, updates+1):
        optimizer.zero_grad(set_to_none=True)
        z = logits(features[win[step-1]], w, b)
        target = y[step-1, :, None].expand(-1, len(depths))
        # Sum per-layer means to retain the scale of each independent objective.
        loss = F.cross_entropy(z.flatten(0, 1), target.flatten(), reduction="sum") / 64
        loss.backward()
        optimizer.step()
        if step % every:
            continue
        with torch.no_grad():
            p = aggregate(logits(xdev, w, b).softmax(-1).cpu().numpy(), dev)
            if not np.isfinite(p).all():
                raise FloatingPointError("catalogue dev output")
            for i, depth in enumerate(depths):
                metric = macro(dev["y"], p[:, i].argmax(1), 12)
                history.append(dict(step=step, depth=depth, dev=metric))
                if i not in best or metric > best[i]["dev"]:
                    best[i] = dict(history[-1], weight=w[i].cpu().numpy().copy(),
                                   bias=b[i, 0].cpu().numpy().copy())
    if not best:
        raise ValueError("no checkpoints")
    winner = max(best, key=lambda i: (best[i]["dev"], depths[i], -best[i]["step"]))
    weights, biases = [np.stack([best[i][key] for i in range(len(depths))]) for key in ("weight", "bias")]
    out.mkdir(exist_ok=True, parents=True)
    head = out / "catalogue.npz"
    np.savez(head, weights=weights, biases=biases, steps=[v["step"] for v in best.values()],
             depth=depths, selected=winner, seed=seed)
    result = dict(seed=seed, selected=winner, depth=depths[winner], step=best[winner]["step"],
                  history=history, plan_sha=schedule_sha, heads_sha=sha256(head), labels=TYPES)
    for role, subset in (("dev", dev), ("calibration", calibration)):
        with torch.no_grad():
            logit = features[subset["ix"], winner] @ torch.as_tensor(weights[winner], device=device)
            logit = logit + torch.as_tensor(biases[winner], device=device)
            probabilities = aggregate(logit.softmax(-1).cpu().numpy(), subset)
        dest = out/(role+".npz")
        np.savez(dest, ids=[v["id"] for v in subset["records"]], counts=subset["counts"],
                 probabilities=probabilities, logits=logit.cpu().numpy())
        result[role+"_sha"] = sha256(dest)
        if role == "calibration":
            result["calibration"] = choose_threshold(1-probabilities[:, -1], subset["y"] != 11,
                                                     np.ones(len(probabilities)))
    result["seconds"] = time.monotonic()-start
    save(out/"lock.json", result)
    log("catalogue_locked", seed=seed, seconds=result["seconds"], schedule=schedule_sha)
    return result


def source_heads(root, features, out, depths, device="cuda"):
    import torch
    meta = read(root/"audio.json")
    if sha256(root/"source.jsonl") != meta["hashes"]["source.jsonl"]:
        raise ValueError("source receipt")
    source = {r["id"]: r for r in rows(root/"source.jsonl") if r["task"] == "clips"}
    manifest = read(features/"receipt.json")
    if (sha256(features/"features.npy") != manifest["features_sha"]
            or sha256(features/"index.jsonl") != manifest["index_sha"]):
        raise ValueError("features changed")
    records = [dict(source[i["id"]], **i) for i in rows(features/"index.jsonl")]
    if len(records) != len(source) or {r["id"] for r in records} != set(source):
        raise ValueError("catalogue ID mismatch")
    x = torch.from_numpy(np.load(features/"features.npy", allow_pickle=False)).to(device)
    if x.shape[0] != records[-1]["stop"] or x.shape[1] != len(depths):
        raise ValueError("catalogue shape")
    result = dict(heads={}, feature_receipt=manifest, source_sha=meta["hashes"]["source.jsonl"])
    for seed in SEEDS:
        fit = train(x, records, depths, seed, out/str(seed))
        result["heads"][str(seed)] = sha256(out/str(seed)/"lock.json")
        if macro_from_npz(out/str(seed)/"dev.npz", source) != max(v["dev"] for v in fit["history"]):
            raise ValueError("selected dev head does not reproduce its predictions")
    write_rows(out/"windows.jsonl", rows(features/"index.jsonl"))
    save(out/"trained.json", result)
    return result


def macro_from_npz(file, source):
    with np.load(file, allow_pickle=False) as state:
        y = np.array([TYPES.index(source[i]["label"]) for i in state["ids"]])
        return macro(y, state["probabilities"].argmax(1), 12)


def restore(out, seed):
    training = read(out/"trained.json")
    path = out/str(seed)
    if sha256(path/"lock.json") != training["heads"][str(seed)]:
        raise ValueError("selection changed")
    info = read(path/"lock.json")
    if sha256(path/"catalogue.npz") != info["heads_sha"]:
        raise ValueError("checkpoint changed")
    with np.load(path/"catalogue.npz", allow_pickle=False) as state:
        if (int(state["seed"]) != seed or int(state["selected"]) != info["selected"]
                or int(state["steps"][info["selected"]]) != info["step"]):
            raise ValueError("seed or step mismatch")
        return info, state["weights"], state["biases"]
