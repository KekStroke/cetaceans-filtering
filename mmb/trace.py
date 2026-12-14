"""Optional per-rank audit for paired SSL training and restarts."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .io import log, save, sha256

PENDING = []
START = LAST = time.monotonic()


def rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def record(name, item):
    path = Path(os.environ["MMB_TRACE"]) / f"{name}-rank{rank()}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(item, allow_nan=False, separators=(",", ":"))+"\n")


def observe_mask(training, update, ids, mask):
    if not os.getenv("MMB_TRACE"):
        return
    bits = np.packbits(mask.detach().cpu().numpy().astype(bool), axis=-1)
    if bits.shape[0] != 3*len(ids):
        raise ValueError("expected three masked clones")
    if training:
        PENDING.append((ids.tolist(), hashlib.sha256(bits).digest()))
    else:
        record("validation", dict(update=int(os.environ["MMB_VALID_AT"]), model_update=update, ids=ids.tolist(), width=mask.shape[-1],
               masks=[hashlib.sha256(block).hexdigest() for block in bits.reshape(len(ids), -1)]))


def validation_loss(ids, mask, loss):
    """Recover sums over masked positions per physical window, before reduction."""
    if not os.getenv("MMB_TRACE"):
        return
    n = len(ids)
    counts = mask.detach().reshape(n, -1).sum(-1)
    if counts.min() != counts.max() or int(counts.sum()) != loss.shape[0]:
        raise ValueError("unexpected number of masked positions")
    per_window = loss.detach().reshape(n, -1).sum(1, dtype=torch.float64).tolist()
    record("loss", dict(update=int(os.environ["MMB_VALID_AT"]), ids=ids.tolist(),
                        counts=counts.tolist(), sums=per_window))


def initial_student(model):
    """Hash tensor values, avoiding pickle metadata and device-dependent names."""
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode("ascii"))
        raw = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(raw)
    return digest.hexdigest()


def rate(update, warmup, total):
    if update < warmup:
        return 1e-4 * update / warmup
    return .5e-4 * (1+math.cos(math.pi*(update-warmup)/(total-warmup+1)))


def completed(trainer, samples, outcome, cfg):
    global LAST
    n = trainer.get_num_updates()
    if outcome is None:
        raise RuntimeError("skipped optimization step")
    if len(PENDING) != len(samples):
        raise ValueError(f"missing mask batches ({len(PENDING)} for {len(samples)})")
    ids = [i for values, _ in PENDING for i in values]
    observed = [i for s in samples for i in s["net_input"]["window_id"].tolist()]
    if ids != observed or len(ids) != 40 or len(set(ids)) != len(ids):
        raise ValueError("not exactly 40 distinct input windows per rank")
    digest = hashlib.sha256(b"".join(part for _, part in PENDING)).hexdigest()
    PENDING.clear()
    lr = float(trainer.get_lr())
    if not math.isclose(lr, rate(n, cfg.lr_scheduler.warmup_updates, cfg.optimization.max_update),
                        rel_tol=1e-5, abs_tol=1e-11):
        raise ValueError(f"unexpected lr {n} {lr}")
    elapsed = time.monotonic()-START
    values = dict(update=n, lr=lr, elapsed=elapsed, rows=[i for s in samples for i in s["id"].tolist()],
                  mask_sha=digest, ids_sha=hashlib.sha256(np.array(ids, dtype="<i8")).hexdigest())
    if n <= 2:
        values["ids"] = ids
    for k in ("loss", "grad_norm", "target_var", "pred_var", "ema_decay"):
        if k in outcome:
            values[k] = float(outcome[k])
    record("training", values)
    if rank() == 0 and (n <= 2 or time.monotonic()-LAST >= 55 or n == cfg.optimization.max_update):
        LAST = time.monotonic()
        log("ssl_step", update=n, elapsed=elapsed, lr=lr, unique=len(ids), loss=values.get("loss"),
            memory=torch.cuda.max_memory_allocated(), mask=digest)


def continuation(samples, step, verify):
    """Record the *next* batch after a pause is durable, check before training."""
    path = Path(os.environ["MMB_TRACE"])/f"next-{step}-{rank()}.json"
    ids = [n for s in samples for n in s["net_input"]["window_id"].tolist()]
    rows = [n for s in samples for n in s["id"].tolist()]
    digest = hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest()
    record = dict(step=step, rows=rows, ids_sha=digest, rank=rank(), index=os.environ["MMB_INDEX_SHA"])
    if len(ids) != 40 or len(set(ids)) != 40:
        raise ValueError("incomplete resume batch")
    if verify:
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise RuntimeError("continuation would change upcoming IDs")
        log("resume_order", update=step, rank=rank(), digest=digest)
    else:
        save(path, record)


def dump_rng(trainer, cfg):
    n = trainer.get_num_updates()
    base = Path(cfg.checkpoint.save_dir)
    p = base / f"rng-{n}-{rank()}.pt"
    local = p.with_suffix(".part")
    state = dict(update=n, step_lr=float(trainer.get_lr()), data=os.environ["MMB_INDEX_SHA"],
                 source=os.environ["MMB_CODE_SHA"], rate=int(os.environ["MMB_BAND"]),
                 numpy=np.random.get_state(), python=random.getstate(), torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state())
    torch.save(state, local)
    os.replace(local, p)
    save(p.with_suffix(".json"), dict(update=n, digest=sha256(p), rank=rank(), lr=state["step_lr"]))


def restored(trainer, cfg, extra):
    n = trainer.get_num_updates()
    expected = int(os.environ.get("MMB_RESUME", "0"))
    if expected != n or (expected > 0) != (extra is not None):
        raise RuntimeError(f"required restore step {expected}, loaded {n}")
    if n:
        p = Path(cfg.checkpoint.save_dir) / f"rng-{n}-{rank()}.pt"
        if sha256(p) != json.loads(p.with_suffix(".json").read_text(encoding="utf8"))["digest"]:
            raise ValueError("invalid RNG sidecar")
        # Only the local, hash-verified sidecar of our own training run is loaded.
        state = torch.load(p, map_location="cpu", weights_only=False)
        if (state["update"] != n or state["source"] != os.environ["MMB_CODE_SHA"]
                or state["data"] != os.environ["MMB_INDEX_SHA"] or state["rate"] != int(os.environ["MMB_BAND"])
                or not math.isclose(state["step_lr"], float(trainer.get_lr()), rel_tol=1e-6, abs_tol=1e-12)):
            raise ValueError("continuation contract violated")
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state(state["cuda"])
    if n == 0:
        record("init", dict(student=initial_student(trainer.get_model())))
    if rank() == 0:
        log("ssl_initialized", updates=n, lr=float(trainer.get_lr()), band=int(os.environ["MMB_BAND"]),
            code=os.environ["MMB_CODE_SHA"], index=os.environ["MMB_INDEX_SHA"],
            device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
