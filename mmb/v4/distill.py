"""Paired masked regression to an unchanged BEATs teacher with checkpoint restores."""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mmb.frozen import check_files, load_tensors
from mmb.io import log, reserve, save, sha256

from .distill_data import BATCH, COUNT, STEPS, TRAIN, VALID, cache, load_order

HIDDEN = 90
INTERVALS = (40, 5000, 10000, 15000, 20000)
WARM = 2000
MAXLR = 2e-5


def memory_limit():
    values = []
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(name)
        if p.is_file() and p.read_text().strip().isdigit():
            values.append(int(p.read_text().strip()))
    return min([os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), *values]) / 2**30


def schedule(step):
    if not 0 < step <= STEPS:
        raise ValueError("update")
    if step <= WARM:
        return MAXLR * step / WARM
    return MAXLR * (1 + math.cos(math.pi * (step - WARM) / (STEPS - WARM))) / 2


def initialized(root):
    digest = check_files(root, "beats")
    folder = root / "weights/beats"
    sys.path.insert(0, str(folder))
    try:
        from BEATs import BEATs, BEATsConfig
    finally:
        sys.path.pop(0)
    state = load_tensors(next(folder.glob("*.pt")))

    def create():
        net = BEATs(BEATsConfig(state["cfg"]))
        net.load_state_dict(state["model"])
        if len(net.encoder.layers) != 12 or net.predictor is not None:
            raise ValueError("wrong BEATs backbone")
        # All layers execute in all conditions. Other dropout is native.
        net.encoder.layerdrop = 0.0
        return Masked(net).cuda()

    return create, digest


class Masked(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.mask = nn.Parameter(torch.zeros(1, 1, 768))

    def forward(self, mel, mask=None):
        a = self.net
        z = a.patch_embedding(mel[:, None])
        assert z.shape[3] == 8
        v = a.layer_norm(z.flatten(2).transpose(1, 2))
        if a.post_extract_proj is not None:
            v = a.post_extract_proj(v)
        if mask is not None:
            # Replace before any temporal convolution or attention.
            v = torch.where(mask[:, :, None], self.mask.to(v.dtype), v)
        return a.encoder(a.dropout_input(v), padding_mask=None)[0]


def make_opt(model):
    return torch.optim.AdamW(model.parameters(), lr=0.0, weight_decay=0.01, fused=True)


def masks(rng, b):
    ids = np.argpartition(rng.random((b, COUNT), dtype=np.float32), HIDDEN - 1, axis=1)[:, :HIDDEN]
    a = np.zeros((b, COUNT), bool)
    np.put_along_axis(a, ids, True, axis=1)
    return a


def loss_for(model, x, y, mask):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(x.float(), mask)
    p = F.layer_norm(h.float(), (768,))
    t = F.layer_norm(y.float(), (768,))
    per = (p - t).square().mean(-1)
    return (per * mask).sum() / (HIDDEN * len(p))


def get(data, i):
    if callable(data):
        return data(i)
    index = torch.from_numpy(np.asarray(i, dtype=np.int64))
    return tuple(t.index_select(0, index).cuda(non_blocking=True) for t in data)


@torch.no_grad()
def validate(model, data, count):
    model.eval()
    rng = np.random.default_rng(2027)
    v = torch.zeros((), device="cuda")
    for j in range(TRAIN, TRAIN + count, BATCH):
        x, y = get(data, np.arange(j, j + BATCH))
        mask = torch.from_numpy(masks(rng, BATCH)).cuda()
        v += loss_for(model, x, y, mask) * BATCH
    if not torch.isfinite(v):
        raise FloatingPointError("validation")
    return float(v) / count


def save_and_restore(create, folder, model, opt, rng, contract, step, example):
    """Probe through a real round trip. RNG is reinstated after module construction."""
    model.eval()
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"U{step}.pt"
    reserve(folder, 2 * 2**30)
    if path.exists():
        raise FileExistsError(path)
    npstate = np.random.get_state()
    numpy = [npstate[0], npstate[1].tolist(), *npstate[2:]]
    bundle = dict(
        contract=contract,
        step=step,
        model=model.state_dict(),
        opt=opt.state_dict(),
        sampler=rng.bit_generator.state,
        numpy=numpy,
        torch_rng=torch.get_rng_state(),
        device_rng=torch.cuda.get_rng_state(),
        next_lr=schedule(step + 1) if step < STEPS else None,
    )
    stage = path.with_suffix(".part")
    torch.save(bundle, stage)
    os.replace(stage, path)
    digest = sha256(path)
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    if (
        loaded["contract"] != contract
        or loaded["step"] != step
        or loaded["next_lr"] != (schedule(step + 1) if step < STEPS else None)
    ):
        raise ValueError("checkpoint or learning rate")
    rebuilt = create().eval()
    rebuilt.load_state_dict(loaded["model"])
    optimizer = make_opt(rebuilt)
    optimizer.load_state_dict(loaded["opt"])
    for state in optimizer.state.values():
        if int(state["step"]) != step:
            raise ValueError("optimizer age")
    if not optimizer.state:
        raise ValueError("empty optimizer")
    with torch.no_grad():
        torch.testing.assert_close(model(example.float()), rebuilt(example.float()), rtol=0, atol=0)
    np.random.set_state(
        (loaded["numpy"][0], np.array(loaded["numpy"][1], dtype=np.uint32), *loaded["numpy"][2:])
    )
    rng.bit_generator.state = loaded["sampler"]
    torch.set_rng_state(loaded["torch_rng"])
    torch.cuda.set_rng_state(loaded["device_rng"])
    save(
        folder / f"U{step}.json",
        dict(contract=contract, sha256=digest, step=step, next_lr=loaded["next_lr"]),
    )
    log("adapter_restored", step=step, sha256=digest, next_lr=loaded["next_lr"])
    return rebuilt, optimizer, digest


def train(create, config, data, order, indices, models, reports, downstream):
    seed = config["seed"]
    name = config["name"]
    order_sha = hashlib.sha256(order.astype("<i8")).hexdigest()
    slots = indices[order]
    config = dict(
        config,
        order=order_sha,
        content=hashlib.sha256(slots.astype("<i8")).hexdigest(),
        examples=int(slots.size),
        distinct=int(np.unique(slots).size),
        hours=slots.size * 2.5 / 3600,
    )
    folder = models / name
    out = reports / name
    if out.exists() or folder.exists():
        raise FileExistsError(name)
    save(out / "config.json", config)
    log("adaptation", name=name, seed=seed, order=order_sha, unique=config["distinct"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = create()
    opt = make_opt(model)
    rng = np.random.default_rng(seed)
    stats = []
    exposure = hashlib.sha256()
    start = tick = time.monotonic()
    history = torch.zeros((), device="cuda")
    previous = 0
    for step, ix in enumerate(slots, 1):
        x, y = get(data, ix)
        raw = masks(rng, len(x))
        exposure.update(raw)
        mask = torch.from_numpy(raw).cuda(non_blocking=True)
        lr = schedule(step)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        model.train()
        loss = loss_for(model, x, y, mask)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
        history += loss.detach()
        if step in INTERVALS or step == 1 or time.monotonic() - tick >= 55:
            a, b = float(history) / (step - previous), float(grad)
            if not np.isfinite([a, b]).all():
                raise FloatingPointError((step, a, b))
            tick = time.monotonic()
            item = dict(step=step, loss=a, gradient=b, seconds=tick - start, lr=lr, errors=0)
            log("adapt_step", name=name, **item, peak_GB=torch.cuda.max_memory_allocated() / 1e9)
            stats.append(item)
            history.zero_()
            previous = step
        if step in INTERVALS:
            item.update(
                mask_hash=exposure.hexdigest(),
                validation=validate(model, data, 400 if step == 40 else VALID),
            )
            log(
                "adapt_validation",
                name=name,
                step=step,
                loss=item["validation"],
                masks=item["mask_hash"],
            )
            save(out / "progress.json", stats)
            if step in (40, 10000, STEPS):
                # Keep full intermediate and final state. The 40-step file is scratch-only.
                checkpoint = Path(os.environ["TMPDIR"]) / "pilot" / name if step == 40 else folder
                model, opt, digest = save_and_restore(
                    create, checkpoint, model, opt, rng, config, step, x[:2]
                )
            if step in (10000, STEPS):
                item.update(sha256=digest)
                downstream.extract(model.net, out / f"U{step}", step, digest)
                save(out / f"ready-{step}.json", item)
                save(out / "progress.json", stats)
    result = dict(
        config=config,
        control=exposure.hexdigest(),
        checkpoint=digest,
        validation=stats[-1]["validation"],
        seconds=time.monotonic() - start,
    )
    save(out / "done.json", result)
    log("adapted", name=name, seconds=result["seconds"], errors=0)
    return result


def main():
    from .distill_transfer import Transfer

    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("--arms", nargs="+", default=["A17", "B17", "RMS17", "A29", "B29", "RMS29"])
    p.add_argument("--skip-base", action="store_true")
    args = p.parse_args()
    if (
        not args.local.is_absolute()
        or torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()
        or "A100" not in torch.cuda.get_device_name()
    ):
        raise ValueError("expected one BF16 A100")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = Path(os.environ["MMB_Y"])
    report = base / "reports/marine-mammal-bench"
    root = base / "datasets/marine-mammal-bench/ssl300-random-v2"
    models = base / "models/marine-mammal-bench/runs" / os.environ["MMB_JOB"]
    out = Path(os.environ["MMB_OUT"])
    budget = memory_limit()
    minimum = 12 + 3 * len(args.arms)
    log(
        "distill_start",
        cpu=int(os.environ["MMB_CPU"]),
        torch=str(torch.__version__),
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        gpu=torch.cuda.get_device_name(0),
        ram_gib=budget,
        free=reserve(out, minimum * 2**30),
        scratch=reserve(args.local, 12 * 2**30),
        conditions=args.arms,
    )
    inputs, orders, mappings, proof = load_order(root, report)
    create, digest = initialized(args.local)
    teacher = create().eval().requires_grad_(False)
    verify = Transfer(report / "v3_controls")
    baseconfig = dict(
        teacher=digest,
        selection=proof,
        torch=str(torch.__version__),
        dropout="published, no layerdrop",
        total=STEPS,
        batch=BATCH,
        mask=HIDDEN,
        tokens=COUNT,
        warmup=WARM,
        max_lr=MAXLR,
        weight_decay=0.01,
        cache="fp16",
        amp="bf16",
        device=torch.cuda.get_device_name(0),
        source=sha256(Path(__file__)),
    )
    save(out / "recipe.json", baseconfig)
    if not args.skip_base:
        for step in (10000, 20000):
            verify.extract(teacher.net, out / "original" / f"U{step}", step, digest["model.pt"])
    data = cache(inputs, teacher, budget)
    del teacher, inputs
    gc.collect()
    torch.cuda.empty_cache()
    receipts = {}
    for name in args.arms:
        arm, seed = name[:-2], int(name[-2:])
        config = dict(baseconfig, name=name, seed=seed, arm=arm)
        study = train(
            create, config, data, orders["seed" + str(seed)], mappings[arm], models, out, verify
        )
        for other in receipts.values():
            if other["config"]["seed"] == seed and (
                other["control"] != study["control"]
                or other["config"]["order"] != study["config"]["order"]
            ):
                raise ValueError("unpaired masks or slot sequences")
        receipts[name] = study
        save(out / "verified.json", receipts)
        gc.collect()
        torch.cuda.empty_cache()
    assert len(receipts) == len(args.arms)
    log("distill_complete", arms=args.arms, errors=0)


if __name__ == "__main__":
    main()
