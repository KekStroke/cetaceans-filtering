"""Small positive/unlabelled ranking model, also usable on a stream of mono WAVs."""

from __future__ import annotations

import argparse
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mmb.io import log, save, sha256, write_rows

from .filter_roles import RATE, SIZE, require

WIDTHS = (24, 48, 96, 128)
SEED = 17
EPOCHS = 25
BATCH = 128


def planes(mel):
    if mel.ndim != 3 or mel.shape[1:] != (240, 128):
        raise ValueError("fbank input")
    x = mel.float()
    x = torch.stack((x - x.mean((1, 2), keepdim=True), x - x.mean(1, keepdim=True)), 1)
    z = x.square().mean((2, 3), keepdim=True).sqrt().clamp_min(0.01)
    return (x / z).clamp(-6, 6)


def drop_bands(x):
    for axis, width in [(2, 12), (3, 8)]:
        length = x.shape[axis]
        shape = (len(x), 1)
        size = torch.randint(width + 1, shape, device=x.device)
        start = torch.floor(torch.rand(shape, device=x.device) * (length + 1 - size))
        dist = torch.arange(length, device=x.device) - start
        kill = (dist >= 0) & (dist < size)
        x = x.masked_fill(kill[:, None, :, None] if axis == 2 else kill[:, None, None, :], 0)
    return x


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 2
        for cout in WIDTHS:
            for _ in range(2):
                layers.extend(
                    [nn.Conv2d(c, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU()]
                )
                c = cout
            layers.append(nn.MaxPool2d(2))
        self.layers = nn.Sequential(*layers)
        self.output = nn.Linear(c, 1)

    def forward(self, mel):
        x = planes(mel)
        if self.training:
            x = drop_bands(x)
        z = self.layers(x).mean(-1).transpose(1, 2)
        value = self.output(z).squeeze(-1)
        return 0.5 * (value.mean(1) + value.topk(3, dim=1).values.mean(1))


def average_precision(y, s):
    y, s = np.asarray(y), np.asarray(s)
    require(len(s) == len(y) and np.isfinite(s).all() and set(y) == {0, 1}, "AP input")
    order = np.argsort(-s, kind="stable")
    ends = np.flatnonzero(np.r_[s[order][:-1] != s[order][1:], True])
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    return float((np.diff(np.r_[0, tp]) * (tp / (ends + 1))).sum() / tp[-1])


def controls(positive, unlabelled, pid, stations, rng):
    """Every second control has local priority, with replacement."""
    byparent = defaultdict(list)
    bystation = defaultdict(list)
    for j in unlabelled:
        byparent[pid[j]].append(j)
        bystation[stations[pid[j]]].append(j)
    n = len(positive)
    selected = rng.choice(unlabelled, n, replace=True)
    match = np.zeros(n, np.int8)
    for i in range(0, n, 2):
        p = pid[positive[i]]
        options = byparent.get(p)
        if options:
            match[i] = 2
        else:
            options = bystation.get(stations[p])
            if options:
                match[i] = 1
        if options:
            selected[i] = options[rng.integers(len(options))]
    return selected, np.bincount(match, minlength=3)


def rate(i, batches):
    if i <= batches:
        return 0.001 * i / batches
    return 0.0005 * (1 + math.cos(math.pi * (i - batches) / ((EPOCHS - 1) * batches)))


def take(cache, ids, device):
    return cache.index_select(0, torch.as_tensor(ids, dtype=torch.long)).to(device)


@torch.no_grad()
def predict(model, cache, ids, part=128):
    model.eval()
    dst = np.empty(len(ids), np.float32)
    device = next(model.parameters()).device
    tic = time.monotonic()
    for j in range(0, len(ids), part):
        dst[j : j + part] = model(take(cache, ids[j : j + part], device)).cpu().numpy()
        if time.monotonic() - tic >= 55:
            log("ranking", done=min(j + part, len(ids)), total=len(ids), errors=0)
            tic = time.monotonic()
    require(np.isfinite(dst).all(), "nonfinite logits")
    return dst


def restore(path, digest, device):
    require(sha256(path) == digest, "model checksum")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(tuple(state["channels"]) == WIDTHS and state["version"] == 1, "model contract")
    net = Detector()
    net.load_state_dict(state["model"], strict=True)
    return net.to(device).eval()


def fit(cache, label, parent, roster, out, store, claims):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Detector().cuda()
    pos, neg, dev = [np.flatnonzero(v) for v in (label == 1, label == 2, label >= 3)]
    y = (label[dev] == 3).astype(int)
    stations = [r["station"] for r in roster]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    half = BATCH // 2
    batches = math.ceil(len(pos) / half)
    target = torch.cat([torch.ones(half), torch.zeros(half)]).cuda()
    criterion = nn.BCEWithLogitsLoss()
    history = []
    best = -1
    store.mkdir(parents=True, exist_ok=True)
    model_path = store / "detector.pt"
    t = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        net.train()
        train = np.concatenate([rng.permutation(pos), rng.choice(pos, batches * half - len(pos))])
        peers, counts = controls(train, neg, parent, stations, rng)
        require(np.all(label[train] == 1) and np.all(label[peers] == 2), "training roles")
        losses = []
        for j in range(batches):
            subset = slice(j * half, (j + 1) * half)
            ids = np.concatenate([train[subset], peers[subset]])
            opt.param_groups[0]["lr"] = rate((epoch - 1) * batches + j + 1, batches)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(take(cache, ids, "cuda")), target)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss))
        score = predict(net, cache, dev)
        ap = average_precision(y, score)
        entry = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            ap=ap,
            lr=opt.param_groups[0]["lr"],
            global_controls=int(counts[0]),
            station=int(counts[1]),
            parent=int(counts[2]),
        )
        require(math.isfinite(entry["loss"]), "non-finite loss")
        history.append(entry)
        if ap > best:
            best = ap
            win = score.copy()
            state = dict(epoch=epoch, channels=list(WIDTHS), model=net.state_dict(), version=1)
            tmp = store / "detector.partial"
            torch.save(state, tmp)
            os.replace(tmp, model_path)
            torch.save(
                dict(
                    step=epoch * batches,
                    optimizer=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                    claims=claims,
                ),
                store / "optimizer.pt",
            )
        log(
            "detector_epoch",
            epoch=epoch,
            ap=ap,
            loss=entry["loss"],
            best=best,
            seconds=time.monotonic() - t,
        )
        save(out / "curve.json", history)
    digest = sha256(model_path)
    net = restore(model_path, digest, "cuda")
    actual = predict(net, cache, dev)
    np.testing.assert_allclose(win, actual, rtol=1e-5, atol=1e-5)
    require(np.ptp(actual) > 1e-6 and np.isfinite(win).all(), "degenerate predictor")
    np.savez(out / "dev_logits.npz", slots=dev, logit=actual)
    report = dict(
        best_epoch=1 + np.argmax([r["ap"] for r in history]).item(),
        best_dev_ap=best,
        seed=SEED,
        steps=batches * EPOCHS,
        parameters=sum(p.numel() for p in net.parameters()),
        checksum=digest,
        optimizer=sha256(store / "optimizer.pt"),
        curve=sha256(out / "curve.json"),
        validation_logits=sha256(out / "dev_logits.npz"),
        restore_max_error=float(np.abs(win - actual).max()),
        contract=claims,
        fit=[int(len(pos)), int(len(neg))],
        dev=[int(y.sum()), int(len(y) - y.sum())],
    )
    save(out / "detector.json", report)
    save(store / "detector.json", report)
    return net, report


def wave_fbank(x, device):
    from mmb.frozen import Fbank

    with torch.no_grad():
        return (
            Fbank(True)(torch.as_tensor(x, dtype=torch.float32, device=device))[:, :240]
            .contiguous()
            .half()
        )


def stream(files, model, device, batch):
    import soundfile as sf

    for f in files:
        with sf.SoundFile(f) as h:
            require(
                h.channels == 1 and h.samplerate == RATE and len(h) >= SIZE,
                "expected 16 kHz mono with at least one full window",
            )
            for start in range(0, len(h) - SIZE + 1, batch * SIZE):
                n = min(batch, (len(h) - start) // SIZE)
                x = h.read(n * SIZE, dtype="float32").reshape(n, SIZE)
                with torch.no_grad():
                    score = model(wave_fbank(x, device)).cpu().numpy()
                require(np.isfinite(score).all(), "invalid input")
                for j, v in enumerate(score):
                    yield dict(
                        file=f.name, first_frame=start + j * SIZE, frames=SIZE, logit=float(v)
                    )


def main():
    parser = argparse.ArgumentParser(
        description="Score the non-overlapping complete 2.5 s windows of each recording."
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument("checksum")
    parser.add_argument("out", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch", type=int, default=32)
    opt = parser.parse_args()
    require(
        not opt.out.exists()
        and len(set(f.name for f in opt.files)) == len(opt.files)
        and 0 < opt.batch <= 128,
        "inputs",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    log(
        "device",
        device=opt.device,
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        limits={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    model = restore(opt.weights, opt.checksum, opt.device)
    digest = write_rows(opt.out, stream(opt.files, model, opt.device, opt.batch))
    log("scores_ready", digest=digest, errors=0)


if __name__ == "__main__":
    main()
