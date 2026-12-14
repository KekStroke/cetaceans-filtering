"""Validate actual exposure, initialization, mask identity and checkpoint contents."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .io import log, read, rows, save, sha256


def check_traces(path, updates, training_count):
    train, validations = [], []
    for rank in range(2):
        logdir = path / "trace"
        train.append(list(rows(logdir/f"training-rank{rank}.jsonl")))
        validations.append(list(rows(logdir/f"validation-rank{rank}.jsonl")))
    for column in train:
        if [v["update"] for v in column] != list(range(1, updates+1)):
            raise ValueError("skipped training updates")
    order, masks = hashlib.sha256(), hashlib.sha256()
    seen, passes = set(), 0
    for a, b in zip(*train):
        subset = a["rows"] + b["rows"]
        if len(subset) != 80 or min(subset) < 0 or max(subset) >= training_count:
            raise ValueError("incomplete update")
        seen.update(subset)
        order.update(np.asarray(subset, dtype="<i8"))
        masks.update(bytes.fromhex(a["mask_sha"])+bytes.fromhex(b["mask_sha"]))
        if a["update"]*80 % training_count == 0:
            if len(seen) != training_count:
                raise ValueError("windows not visited exactly once per pass")
            passes += 1
            seen.clear()
    if len(seen) != updates*80 % training_count:
        raise ValueError("duplicate exposure")
    validation = {}
    for batch in validations[0]+validations[1]:
        for ident, digest in zip(batch["ids"], batch["masks"]):
            val = validation.setdefault(batch["update"], {})
            if ident in val:
                raise ValueError("duplicate validation window")
            val[ident] = digest
    if len(validation) < 2:
        raise ValueError("validation repetitions required")
    first = validation[min(validation)]
    if not all(table == first for table in validation.values()):
        raise ValueError("validation masks shifted with updates")
    digest = hashlib.sha256()
    for i in sorted(first):
        digest.update(i.to_bytes(8, "little"))
        digest.update(bytes.fromhex(first[i]))
    return dict(updates=updates, pass_count=passes, windows=updates*80, seconds_exposed=updates*200,
                order=order.hexdigest(), masks=masks.hexdigest(), valid_count=len(first),
                valid_steps=sorted(validation), validation_mask=digest.hexdigest(),
                first_validation={str(i): first[i] for i in sorted(first)[:100]},
                elapsed=train[0][-1]["elapsed"], final_lr=train[0][-1]["lr"])


def exposure(path, manifest, audit):
    """Check all training IDs against the released order and summarize validation by source."""
    train = np.array([int(r["window_id"][:15], 16) for r in rows(manifest/"pretrain.jsonl")],
                     dtype="<i8")
    valid = {int(r["window_id"][:15], 16): r["family"] for r in rows(manifest/"valid_0.jsonl")}
    if (audit["valid_count"] != len(valid) or len(set(train)) != len(train) or set(train) & valid.keys()):
        raise ValueError("index identity collision")
    if not len(train) or len(train) % 80:
        raise ValueError("incomplete update in index")
    init, losses, seen = set(), {}, {}
    warmup = audit["updates"]//10
    for rank in range(2):
        folder = path/"trace"
        init.update(r["student"] for r in rows(folder/f"init-rank{rank}.jsonl"))
        history = list(rows(folder/f"training-rank{rank}.jsonl"))
        for r in history:
            if r["ids_sha"] != hashlib.sha256(train[r["rows"]]).hexdigest():
                raise ValueError("row to window identity changed")
        if rank == 0:
            after = set(audit["valid_steps"])
            dt = np.array([b["elapsed"]-a["elapsed"] for a, b in zip(history, history[1:])
                           if a["update"] >= warmup and a["update"] not in after])
            if len(dt) and np.all(dt > 0):
                audit["throughput"] = dict(measured=len(dt), seconds=float(dt.sum()),
                    median=float(np.median(dt)), p95=float(np.quantile(dt, .95)),
                    updates_per_hour=float(3600/dt.mean()))
        for r in rows(folder/f"loss-rank{rank}.jsonl"):
            u = r["update"]
            for i, n, value in zip(r["ids"], r["counts"], r["sums"]):
                got = seen.setdefault(u, set())
                if i in got or not n or not np.isfinite(value):
                    raise ValueError("invalid validation observation")
                got.add(i)
                cell = losses.setdefault(u, {}).setdefault(valid[i], dict(masked=0, total=0., windows=0))
                cell["masked"] += n
                cell["total"] += value
                cell["windows"] += 1
    if (len(init) != 1 or sorted(seen) != audit["valid_steps"] or
            any(v != valid.keys() for v in seen.values())):
        raise ValueError("initialization or validation coverage")
    for step in losses.values():
        for item in step.values():
            item["loss"] = item["total"]/item["masked"]
    audit.update(initial_student=init.pop(), validation_losses=losses, train_count=len(train),
                 unique_train_windows=min(len(train), audit["windows"]),
                 repeated_windows=max(0, audit["windows"]-len(train)),
                 missing_in_last_pass=(-audit["windows"]) % len(train))


def inspect_state(folder, updates):
    import torch
    from animal2vec.torch2_compat import apply_torch2_fairseq_compat
    apply_torch2_fairseq_compat()
    path = folder/"checkpoints/checkpoint_last.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = state["optimizer_history"][-1]
    cursor = state["extra_state"]["train_iterator"]
    if (not state["model"]["_ema"] or not state["last_optimizer_state"]
            or step["num_updates"] != updates or "lr_scheduler_state" not in step):
        raise ValueError("not a resumable student checkpoint")
    for rank in range(2):
        side = path.parent/f"rng-{updates}-{rank}.pt"
        if read(side.with_suffix(".json"))["digest"] != sha256(side):
            raise ValueError("bad rank state")
    return dict(bytes=path.stat().st_size, checkpoint=sha256(path), step=updates,
                epoch=cursor["epoch"], position=cursor["iterations_in_epoch"],
                student_keys=len(state["model"])-1, ema_keys=len(state["model"]["_ema"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--reference", type=Path)
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()
    audit = check_traces(args.path, args.updates, args.count)
    if args.manifest:
        exposure(args.path, args.manifest, audit)
    if args.reference:
        other = read(args.reference/"checked.json")
        keys = ["masks", "order", "validation_mask", "valid_steps"]
        if "initial_student" in audit:
            keys.append("initial_student")
        if not all(audit[k] == other[k] for k in keys):
            raise ValueError("unpaired conditions")
    state = inspect_state(args.checkpoint, args.updates)
    save(args.path/"checked.json", dict(audit, state=state))
    log("verified", path=args.path.name, updates=audit["updates"], elapsed=audit["elapsed"],
        order=audit["order"], masks=audit["masks"], validation=audit["validation_mask"],
        throughput=audit.get("throughput"), **state)
