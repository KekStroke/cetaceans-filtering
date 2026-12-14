"""Extract frozen student features with development and final data kept separate."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np

from .controlled import Reader
from .io import key, log, read, save, sha256


def tasks(band, update):
    if band not in (8000, 16000, 32000) or update not in (40, 10000, 20000):
        raise ValueError("unknown condition")
    # S interim always uses the same P-varying, D8 development cohort.
    spec = [("species", 16000)]
    if update == 20000 and band != 16000:
        spec.append(("species", band))
    if band <= 16000:
        spec.append(("hiceas", band))
    return spec


def selected(reader, task, hz, update):
    result = []
    for ident, r in sorted(reader.items.items()):
        if r["task"] != task or hz not in r["digital_rates"]:
            continue
        if update != 20000 and not r["interim"]:
            continue
        result.append(ident)
    if update == 40:
        return result[:4]
    if task == "hiceas" and len(result) != (545 if update == 10000 else 677):
        raise ValueError("wrong HICEAS cohort")
    if not result:
        raise ValueError("no inputs for this cohort")
    return result


def clips(reader, inputs, task, hz):
    for ident in inputs:
        audio = reader.signal(ident, hz)
        if task == "species":
            count = min(len(audio), 96000)
            padded = np.zeros(96000, dtype=np.float32)
            padded[:count] = audio[:count]
            yield ident, padded, count
        else:
            m = reader.index[reader.items[ident]["parent_id"]]
            if m["master_hz"] != 22050:
                raise ValueError("unexpected HICEAS clock")
            count = max(0, (m["master_frames"]-220500)//110250+1)
            for j in range(count):
                piece = audio[160000*j:160000*j+320000]
                if len(piece) != 320000:
                    raise ValueError("incomplete HICEAS window")
                yield key("boing", ident, 5*j), piece, 320000


def run_rank(rank, args, scratch):
    import torch
    from .student import Student
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reader = Reader(args.inputs, verify=False)
    model = Student(args.checkpoint, args.update, f"cuda:{rank}", args.digest)
    for task, hz in tasks(args.band, args.update):
        ids = selected(reader, task, hz, args.update)[rank::args.workers]
        h = task == "hiceas"
        if h:
            from .teacher import accelerate
            model.model.bfloat16()
            accelerate(model.model, (2000, 8000))
            model.fast = True
            # Run the reference parity guard at a bounded sequence length.
            rng = np.random.default_rng(101)
            model.pool(rng.normal(size=(1, 80000)).astype(np.float32), last=True)
        names, values, counts, fallback = [], [], [], []
        pending = []
        start = last = time.monotonic()

        def emit():
            a, x, lens = zip(*pending)
            v, valid, edges = model.pool(np.stack(x), lens, last=h)
            names.extend(a)
            counts.extend(valid)
            fallback.extend(edges)
            values.append(v[:, 0] if h else v)
            pending.clear()

        for entry in clips(reader, ids, task, hz):
            pending.append(entry)
            if len(pending) == (2 if h else args.batch):
                emit()
            if time.monotonic()-last > 50:
                log("extract", rank=rank, task=task, hz=hz, windows=len(names), seconds=time.monotonic()-start)
                last = time.monotonic()
        if pending:
            emit()
        if not names or len(set(names)) != len(names):
            raise ValueError("empty or duplicated embeddings")
        path = scratch/f"{task}_{hz}_{rank}.npz"
        np.savez(path, id=np.array(names), features=np.concatenate(values), counts=counts, fallback=fallback)
        log("embedded", task=task, rank=rank, hz=hz, n=len(names), seconds=time.monotonic()-start,
            memory=torch.cuda.max_memory_allocated(rank), checkpoint=model.digest)
    save(scratch/f"rank{rank}.json", dict(sha256=model.digest, geometry=model.clock,
                                          threads=torch.get_num_threads(), interop=torch.get_num_interop_threads()))


def extract(args):
    import torch
    from torch.multiprocessing import spawn
    if args.workers < 1 or args.workers > 2 or torch.cuda.device_count() < args.workers:
        raise ValueError("one extraction owner per assigned GPU required")
    if sha256(args.checkpoint) != args.digest:
        raise ValueError("unverified student")
    reader = Reader(args.inputs)
    args.out.mkdir(exist_ok=False, parents=True)
    receipt = dict(update=args.update, band=args.band, student_sha256=args.digest,
                   interim=args.update == 10000, technical=args.update == 40,
                   inputs=sha256(args.inputs/"pack.json"), species={}, layers=[4, 8, 12, 16],
                   precision=dict(species="float32", hiceas="bf16/float32 pooling"))
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        if args.workers == 1:
            run_rank(0, args, scratch)
        else:
            spawn(run_rank, args=(args, scratch), nprocs=args.workers, join=True)
        ranks = [read(scratch/f"rank{i}.json") for i in range(args.workers)]
        if not all(r == ranks[0] and r["sha256"] == args.digest for r in ranks):
            raise ValueError("rank mismatch")
        receipt["runtime"] = ranks[0]
        for task, hz in tasks(args.band, args.update):
            items = []
            for i in range(args.workers):
                with np.load(scratch/f"{task}_{hz}_{i}.npz", allow_pickle=False) as z:
                    items.append(dict(z))
            d = {k:np.concatenate([part[k] for part in items]) for k in items[0]}
            order = np.argsort(d["id"])
            n = len(order)
            if (len(set(d["id"])) != n or not np.isfinite(d["features"]).all()
                    or min(d["counts"]) < 1):
                raise ValueError("bad features")
            if task == "species":
                if set(d["id"]) != set(selected(reader, task, hz, args.update)) or d["features"].shape != (n, 4, 1024):
                    raise ValueError("species coverage")
                f = args.out/f"species_{hz}.npz"
            else:
                if ((args.update != 40 and n != (5975 if args.update == 10000 else 7427))
                        or d["features"].shape != (n, 1024) or not np.all(d["counts"] == 7999)):
                    raise ValueError("HICEAS coverage")
                f = args.out/"hiceas.npz"
            np.savez(f, **{k:v[order] for k,v in d.items()})
            if task == "species":
                receipt["species"][str(hz)] = dict(sha256=sha256(f), n=n, fallback=int(d["fallback"].sum()))
            else:
                receipt.update(hiceas=sha256(f), physical_rate=hz, windows=n)
    save(args.out/"features.json", receipt)
    log("features_complete", band=args.band, update=args.update, checksum=sha256(args.out/"features.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("inputs", "checkpoint", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("digest")
    p.add_argument("band", type=int)
    p.add_argument("update", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch", type=int, default=3)
    extract(p.parse_args())
