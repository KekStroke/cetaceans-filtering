"""Raw-waveform contrastive boundary detector after Bermant et al. (2022).

See DESIGN.md for differences to their pipeline. This stage uses no labels:
a new model and BN buffers for each source and rotation. Thresholds are fitted
in a separate process only after scores have been frozen.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F

from mmb.clickdata import source_split
from mmb.controlled import Reader
from mmb.events import H
from mmb.io import log, read, reserve, rows, save, sha256

RATE = 48000
FIELD = 136
STRIDE = 48
RAMP = 96
WIDTH = RATE // 2 + FIELD
BATCH = 64
STEPS = 12500
EPOCHS = (5, 10, 50)
TAGS = ["D0"] + [f"W{i}" for i in range(10)]
SEEDS = (5, 11, 23)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        h = torch.sinc((torch.arange(51) - 25) * 0.125) * torch.blackman_window(51)
        high = -h / h.sum()
        high[25] += 1
        self.register_buffer("hp", high[None, None])
        self.register_buffer("edge", 0.5 + 0.5 * torch.cos(torch.arange(RAMP) * torch.pi / RAMP))
        layers = []
        channels = 1
        for width, step in ((8, 4), (6, 3), (4, 2), (4, 2)):
            layers.extend(
                (nn.Conv1d(channels, 128, width, step), nn.BatchNorm1d(128), nn.LeakyReLU())
            )
            channels = 128
        self.encoder = nn.Sequential(*layers)
        self.project = nn.Linear(128, 32)

    def filter(self, x):
        y = F.conv1d(x[:, None], self.hp, padding=25)
        y[:, :, :RAMP] *= self.edge.flip(0)
        y[:, :, -RAMP:] *= self.edge
        return y

    def encode(self, filtered):
        return torch.tanh(self.project(self.encoder(filtered).transpose(1, 2))).float()

    def forward(self, x):
        y = self.filter(x)
        with torch.autocast("cuda", enabled=x.is_cuda, dtype=torch.bfloat16):
            return self.encode(y)


def objective(z, rng):
    # One time permutation shared by the minibatch, as in the reference code.
    unit = F.normalize(z, dim=-1)
    which = torch.randperm(z.shape[1] - 1, generator=rng, device=z.device)
    a = unit[:, :-1]
    positive = (a * unit[:, 1:]).sum(-1)
    negative = (a * unit.index_select(1, which)).sum(-1)
    return F.softplus(negative - positive).mean()


def split_checked(records, tag, parents):
    roles = source_split(records, tag[0], int(tag[1:]))
    used = set()
    for name, ids in roles.items():
        current = {parents[i] for i in ids}
        if current & used:
            raise ValueError("shared recording across roles: " + name)
        used |= current
    return roles


def audio_pack(controls, route):
    doc = read(route / "route.json")
    if sha256(route / "route.jsonl") != doc["route"]:
        raise ValueError("routing")
    records = [r for r in rows(route / "route.jsonl") if r["task"] == "clicks"]
    data = Reader(controls)
    parents = {r["id"]: data.items[r["id"]]["parent_id"] for r in records}
    if len(parents) != 120:
        raise ValueError("click coverage")
    splits = {tag: split_checked(records, tag, parents) for tag in TAGS}
    cpu = {}

    def convert(r):
        k = r["id"]
        x, sr = data.master(k)
        if sr != 32000 or 32000 not in data.items[k]["digital_rates"]:
            raise ValueError("click bandwidth")
        y = resample_poly(x, 3, 2)
        if not np.isfinite(y).all() or abs(len(y) - r["duration_ns"] * RATE / 1e9) > 4:
            raise ValueError("master clock")
        return k, y

    tick = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        for k, y in pool.map(convert, records):
            cpu[k] = y
            if time.monotonic() - tick > 55:
                log("boundary_decode", files=len(cpu), errors=0)
                tick = time.monotonic()
    flat = torch.empty(sum(map(len, cpu.values())), device="cuda", dtype=torch.float32)
    offsets = {}
    start = 0
    for k, y in cpu.items():
        flat[start : start + len(y)].copy_(torch.from_numpy(y))
        offsets[k] = (start, len(y))
        start += len(y)
    log(
        "boundary_inputs",
        parents=len(set(parents.values())),
        files=len(records),
        samples=start,
        route=doc["route"],
        controls=sha256(controls / "pack.json"),
        hours=start / float(RATE * 3600),
    )
    return records, splits, flat, offsets, parents


class Batches:
    def __init__(self, ids, offsets, flat):
        keep = [k for k in sorted(ids) if offsets[k][1] > WIDTH]
        if not keep:
            raise ValueError("no full source windows")
        self.omitted = sorted(set(ids) - set(keep))
        self.start, self.length = torch.tensor([offsets[k] for k in keep], device=flat.device).T
        self.audio = flat
        self.index = torch.arange(WIDTH, device=flat.device)

    def batches(self, count, rng):
        ids = torch.multinomial(self.length.float(), count, replacement=True, generator=rng)
        w = torch.rand(count, device=ids.device, generator=rng)
        start = self.start[ids] + (w * (self.length[ids] - WIDTH)).long().clamp(min=0)
        for u in start.split(BATCH):
            yield self.audio[u[:, None] + self.index]


@torch.inference_mode()
def predict(model, x, nodes):
    # No artificial boundary at chunk edges. Filter once; overlap the exact
    # receptive field for each group of adjacent pairs.
    y = model.filter(x[None])
    length = (len(x) - FIELD) // STRIDE
    result = []
    for start in range(0, length, 16000):
        n = min(length - start, 16000)
        a = start * STRIDE
        z = model.encode(y[:, :, a : a + n * STRIDE + FIELD])
        assert z.shape[1] == n + 1
        result.append(torch.tanh(0.1 * torch.diff(z, dim=1).square().sum(-1)).ravel())
    d = torch.cat(result)
    # Border pair centres are 91.5 samples from the left edge, then every 48.
    j = (
        torch.arange(nodes, device=x.device, dtype=torch.float64) * (RATE * H / 1e9)
        - (FIELD - 1 + STRIDE) / 2
    ) / STRIDE
    j.clamp_(0, len(d) - 1)
    a = j.long()
    out = torch.lerp(d[a], d[(a + 1).clamp_max(len(d) - 1)], (j - a).float())
    return out.cpu().numpy()


def emit(model, audio, offsets, records, dest, tag, seed, epoch, state_hash, split, stats):
    model.eval()
    dest.mkdir(parents=True, exist_ok=False)
    stamp = time.monotonic()
    task = set().union(*split.values())
    raw = {}
    for rec in records:
        k = rec["id"]
        if k not in task:
            continue
        pos, n = offsets[k]
        size = (rec["duration_ns"] + H - 1) // H
        z = predict(model, audio[pos : pos + n], size)
        if not np.isfinite(z).all() or len(z) != size:
            raise ValueError("invalid NCE predictions")
        raw[k] = z
        if time.monotonic() - stamp > 55:
            log("boundary_predict", tag=tag, seed=seed, files=len(raw), errors=0)
            stamp = time.monotonic()
    assert task == raw.keys()
    file = dest / "distance.npz"
    np.savez(file, **raw)
    save(
        dest / "locked.json",
        dict(
            tag=tag,
            seed=seed,
            epoch=epoch,
            split=split,
            training=stats,
            checkpoint=state_hash,
            sha256=sha256(file),
            files=len(raw),
        ),
    )
    log(
        "boundary_locked",
        tag=tag,
        seed=seed,
        epoch=epoch,
        files=len(raw),
        bytes=file.stat().st_size,
    )


def train(tag, seed, records, split, audio, offsets, dest, state, last, random_control):
    torch.manual_seed(seed)
    model = Detector().cuda()
    opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    train_set = Batches(split["train"], offsets, audio)
    dev = Batches(split["dev"], offsets, audio)
    stats = dict(
        train_omitted=train_set.omitted,
        dev_omitted=dev.omitted,
        seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        epochs=[],
        examples=0,
    )
    state.mkdir(parents=True, exist_ok=False)
    if not last and not random_control:
        raise ValueError("zero updates require a normalization control")
    if random_control:
        # Fit running numerical normalization on train only, leave weights untouched.
        g = torch.Generator(device="cuda").manual_seed(seed)
        shadow = Detector().cuda()
        shadow.load_state_dict(model.state_dict())
        with torch.no_grad():
            for x in train_set.batches(STEPS, g):
                shadow(x)
        if not all(torch.equal(a, b) for a, b in zip(model.parameters(), shadow.parameters())):
            raise ValueError("random-control weights changed during normalization")
        torch.save(shadow.state_dict(), state / "init.pt")
        emit(
            shadow,
            audio,
            offsets,
            records,
            dest / "random",
            tag,
            seed,
            0,
            sha256(state / "init.pt"),
            split,
            stats,
        )
        del shadow
        if last == 0:
            return
    started = tick = time.monotonic()
    for epoch in range(1, last + 1):
        model.train()
        loss_sum = torch.zeros((), device="cuda")
        for x in train_set.batches(STEPS, rng):
            opt.zero_grad(set_to_none=True)
            z = model(x)
            assert z.shape[1:] == (500 + 1, 32)
            loss = objective(z, rng)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(x)
        model.eval()
        with torch.no_grad():
            d = torch.zeros((), device="cuda")
            g = torch.Generator(device="cuda").manual_seed(4242)
            for x in dev.batches(3125, g):
                d += objective(model(x), g) * len(x)
        a, b = float(loss_sum) / STEPS, float(d) / 3125
        assert np.isfinite([a, b]).all()
        stats["epochs"].append(dict(epoch=epoch, train=a, dev=b))
        stats["examples"] += STEPS
        if epoch in (1, 5, 10, last) or time.monotonic() - tick >= 55:
            tick = time.monotonic()
            log(
                "boundary_train",
                tag=tag,
                seed=seed,
                epoch=epoch,
                train=a,
                dev=b,
                seconds=tick - started,
                errors=0,
                peak_GB=torch.cuda.max_memory_allocated() / 1e9,
            )
        if epoch in EPOCHS or epoch == last:
            file = state / f"epoch-{epoch}.pt"
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    generator=rng.get_state(),
                    seed=seed,
                    epoch=epoch,
                    stats=stats,
                    tag=tag,
                    split=split,
                ),
                file,
            )
            verify = torch.load(file, map_location="cpu", weights_only=True)
            assert verify["epoch"] == epoch and verify["split"] == split and verify["seed"] == seed
            restored = Detector().cuda()
            restored.load_state_dict(verify["model"])
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(restored(x[:2]), model(x[:2]), rtol=0, atol=0)
            model = restored
            opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
            opt.load_state_dict(verify["opt"])
            rng.set_state(verify["generator"])
            save(state / f"epoch-{epoch}.json", dict(sha256=sha256(file), stats=stats))
    emit(model, audio, offsets, records, dest / "nce", tag, seed, last, sha256(file), split, stats)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    p.add_argument("--tags", nargs="+", default=TAGS, choices=TAGS)
    p.add_argument("--epochs", type=int, default=50, choices=EPOCHS)
    p.add_argument("--control", action="store_true")
    p.add_argument(
        "--control-only",
        action="store_true",
        help="Run initialization controls without any training updates",
    )
    opts = p.parse_args()
    root = Path(os.environ["MMB_Y"])
    report = root / "reports/marine-mammal-bench"
    dest = Path(os.environ["MMB_OUT"])
    models = root / "models/marine-mammal-bench/runs" / os.environ["MMB_JOB"]
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("one bf16-capable GPU needed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    log(
        "boundary_start",
        plan=vars(opts),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        free=reserve(dest, 6 * 2**30),
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
    )
    records, splits, audio, offsets, parents = audio_pack(
        report / "v3_controls", report / "v4_route"
    )
    save(
        dest / "design.json",
        dict(
            plan=vars(opts),
            split=splits,
            parents=parents,
            seed_role="new initialization and training window sequence",
            source=sha256(Path(__file__)),
        ),
    )
    done = {}
    for seed in opts.seeds:
        for tag in opts.tags:
            name = f"{tag}-{seed}"
            last = 0 if opts.control_only else opts.epochs
            train(
                tag,
                seed,
                records,
                splits[tag],
                audio,
                offsets,
                dest / name,
                models / name,
                last,
                opts.control_only or (opts.control and seed == 5),
            )
            result = "random" if opts.control_only else "nce"
            done[name] = sha256(dest / name / result / "locked.json")
            save(dest / "finished.json", done)
        save(dest / f"seed-{seed}.json", {k: v for k, v in done.items() if k.endswith(f"-{seed}")})
    log("boundary_complete", runs=len(done), errors=0)


if __name__ == "__main__":
    main()
