"""Single-owner driver for paired, checkpointed training and frozen extraction."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from .io import canonical, log, read, reserve, rows, save, sha256
from .ssl_config import configure

BANDS = (8000, 16000, 32000)
FINAL = 20000


def source_key(root):
    """Stable across job names, allocation paths and selected conditions."""
    files = {}
    for base in ("animal2vec", "mmb"):
        for path in sorted((root/base).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".yaml", ".txt"):
                files[path.relative_to(root).as_posix()] = sha256(path)
    if any(k not in files for k in ("animal2vec/train.py", "mmb/indexed.py", "mmb/trace.py", "mmb/production.py")):
        raise ValueError("incomplete source bundle")
    return hashlib.sha256(canonical(files).encode("utf-8")).hexdigest(), files


def ledger(source, report, model, identity, step):
    """Never infer resumption from the mere existence of an output directory."""
    path = report/"contract.json"
    latest = model/"checkpoints/checkpoint_last.pt"
    if not step:
        if path.exists() or model.exists() or report.exists():
            raise FileExistsError("new condition requires empty destination paths")
        model.mkdir(parents=True)
        report.mkdir(parents=True)
        save(path, identity)
        save(model/"contract.json", identity)
        save(report/"source.json", source)
        return
    if (not latest.is_file() or read(path) != identity or read(model/"contract.json") != identity
            or read(report/"source.json") != source):
        raise ValueError("unknown continuation contract")
    for rank in range(2):
        stream = report/"trace"/f"training-rank{rank}.jsonl"
        if [r["update"] for r in rows(stream)] != list(range(1, step+1)):
            raise ValueError("restore requires isolated, cleanly cut trace files")
        for part in ("validation", "loss"):
            if any(r["update"] > step for r in rows(report/"trace"/f"{part}-rank{rank}.jsonl")):
                raise ValueError("later validation belongs in a separate history")
    log("continuation_contract", step=step, digest=sha256(latest), band=identity["band"])


def launch_train(cfg_name, trace, start, stop, total):
    env = os.environ.copy()
    env["MMB_RESUME"] = str(start)
    env.pop("MMB_PAUSE_AT", None)
    if stop != total:
        env["MMB_PAUSE_AT"] = str(stop)
    env["MMB_EXPECT_NEXT"] = "1"
    cmd = [sys.executable, "-m", "animal2vec.train", "--config-name", cfg_name,
           f"hydra.run.dir={trace}/hydra-{start}"]
    began = time.monotonic()
    file = trace/f"train-{start}.log"
    with file.open("x", encoding="utf-8", newline="\n") as stream, subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1) as p:
        for line in p.stdout:
            stream.write(line)
            if (any(marker in line for marker in ('"stage":"ssl_', '"stage":"resume_order"',
                                                   'Stopping training due', 'Traceback (most recent call last)'))
                    or 'Error:' in line):
                stream.flush()
                print(line[-1200:].rstrip(), flush=True)
        code = p.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    log("train_exit", start=start, stop=stop, seconds=time.monotonic()-began, logfile=sha256(file))


def verify(report, state, manifest, step, total, count, valid):
    cmd = [sys.executable, "-m", "mmb.trace_check", str(report), str(state),
           "--updates", str(step), "--count", str(count), "--manifest", str(manifest)]
    subprocess.run(cmd, check=True)
    result = read(report/"checked.json")
    cursor = result["state"]
    if (result["valid_steps"] != list(range(total//4, step+1, total//4))
            or result["valid_count"] != valid or result["windows"] != 80*step
            or cursor["epoch"] != 1+(step*80)//count
            or cursor["position"] != step*10 % (count//8) or cursor["step"] != step):
        raise ValueError("unexpected checkpoint position, validation or exposure")
    if step < total:
        for rank in range(2):
            future = read(report/"trace"/f"next-{step}-{rank}.json")
            if future["step"] != step or future["rank"] != rank:
                raise ValueError("invalid upcoming-batch receipt")
    for rank in range(2):
        for row in rows(report/"trace"/f"training-rank{rank}.jsonl"):
            previous = row["update"]-1
            if previous and previous % (total//4) == 0:
                rec = read(report/"trace"/f"next-{previous}-{rank}.json")
                if (rec["rank"] != rank or rec["step"] != previous or
                        any(rec[k] != row[k] for k in ("rows","ids_sha"))):
                    raise ValueError("next batch changed after checkpoint")
    if os.environ.get("MMB_TRAIN_SAMPLE"):
        from .v4.sampler import check
        check(report, step, result)
        save(report/"checked.json", result)
    save(report/f"checked-{step}.json", result)
    return cursor["checkpoint"]


def inventory(state, step, total):
    """Keep every scheduled interval file plus both RNG streams."""
    epoch_root = state/"checkpoints"
    saved = {}
    for n in range(total//4, step+1, total//4):
        for rank in range(2):
            side = epoch_root/f"rng-{n}-{rank}.pt"
            h = read(side.with_suffix(".json"))
            if not (h["rank"] == rank and h["update"] == n and sha256(side) == h["digest"]):
                raise ValueError("missing RNG state")
        if total == 40 and n != step:
            # The baseline smoke configuration retains only the latest interval.
            continue
        candidates = list(epoch_root.glob(f"checkpoint_*_{n}.pt"))
        if len(candidates) != 1 or candidates[0].stat().st_size < 2**30:
            raise ValueError(f"expected exactly one interval checkpoint at {n}")
        path = candidates[0]
        saved[n] = dict(name=path.name, bytes=path.stat().st_size, sha256=sha256(path))
    save(state/f"saved-{step}.json", saved)
    log("retained_checkpoints", update=step, steps=sorted(saved))
    return saved


def frozen(inputs, ckpt, output, digest, band, step):
    start = time.monotonic()
    cmd = [sys.executable, "-m", "mmb.band_features", str(inputs), str(ckpt), str(output),
           digest, str(band), str(step), "--workers", "2"]
    env = {k:v for k,v in os.environ.items() if k not in ("MMB_TRACE", "MMB_EXPECT_NEXT", "MMB_PAUSE_AT")}
    subprocess.run(cmd, env=env, check=True)
    info = read(output/"features.json")
    if info["student_sha256"] != digest or info["update"] != step or info["band"] != band:
        raise ValueError("downstream receipt mismatch")
    log("extracted", band=band, update=step, seconds=time.monotonic()-start, sha256=sha256(output/"features.json"))


def condition(args, band, index, code, files):
    smoke = args.technical
    total = 40 if smoke else FINAL
    start = args.resume
    half = total//2
    state, report = args.models/f"T{band}", args.out/f"T{band}"
    manifest = args.work/"manifest"
    audit = dict(technical=smoke, band=band, seed=17, updates=total, index=index, source=code,
                 acceptance=args.acceptance, fast_teacher=os.environ.get("MMB_FAST_TEACHER") == "1",
                 compact_bias=os.environ.get("MMB_COMPACT_BIAS") == "1")
    if os.environ.get("MMB_TRAIN_SAMPLE"):
        from .v4.sampler import contract
        audit.update(contract(index))
    args.models.mkdir(parents=True, exist_ok=True)
    log("condition", free=reserve(args.models, 35*2**30), **audit)
    ledger(files, report, state, audit, start)
    os.environ.update(MMB_INDEX_SHA=index, MMB_CODE_SHA=code, MMB_BAND=str(band),
                      MMB_TRACE=str(report/"trace"))
    base = args.source/"animal2vec/configs/cetaceans/pretrain_16khz_5s_torch2.yaml"
    cfg_name = "cetaceans/mmb_v3"
    name = base.parent/"mmb_v3.yaml"
    configure(base, name, manifest, report, band, total, args.workers, indexed=True, checkpoint=state)
    if start:
        digest = verify(report, state, manifest, start, total,
                        6400 if smoke else 410400, 160 if smoke else 21600)
        if inventory(state, start, total)[start]["sha256"] != digest:
            raise ValueError("unverified restart checkpoint")
    for stop in (half, total):
        if stop <= start:
            continue
        launch_train(cfg_name, report, start, stop, total)
        digest = verify(report, state, manifest, stop, total,
                        6400 if smoke else 410400, 160 if smoke else 21600)
        preserved = inventory(state, stop, total)
        if preserved[stop]["sha256"] != digest:
            raise ValueError("interval and latest checkpoints diverge")
        if stop == total or not smoke:
            try:
                frozen(args.inputs, state/"checkpoints/checkpoint_last.pt",
                       report/f"U{stop}", digest, band, stop)
            except subprocess.CalledProcessError as exc:
                if smoke:
                    raise
                save(report/f"extract-error-{stop}.json", dict(code=exc.returncode, sha=digest))
                log("extraction_error", code=exc.returncode, update=stop, band=band)
        start = stop
    final = read(report/f"checked-{total}.json")
    save(report/"completed.json", dict(audit, student=final["state"]["checkpoint"],
                                       receipt=sha256(report/f"checked-{total}.json")))
    return final


def paired(left, right):
    required = ("initial_student", "order", "masks", "valid_steps", "validation_mask", "train_count", "windows")
    if not all(left[k] == right[k] for k in required):
        raise ValueError("unpaired conditions")


def run(args):
    import numpy as np
    import scipy
    import torch
    if (len(set(args.bands)) != len(args.bands) or
            args.resume and (len(args.bands) != 1 or args.resume not in ((10, 20, 30) if args.technical else (5000, 10000, 15000)))):
        raise ValueError("explicit interval continuation requires exactly one condition")
    if (torch.cuda.device_count() != 2 or not all("A100" in torch.cuda.get_device_name(i) for i in range(2))
            or not torch.__version__.startswith("2.2.2") or torch.version.cuda != "12.1"
            or scipy.__version__ != "1.10.1" or np.__version__ != "1.23.5"):
        raise ValueError("unrecognized hardware or software")
    if not all(getattr(args, k).is_absolute() for k in ("out", "models", "source", "inputs", "root", "work")):
        raise ValueError("absolute paths required")
    os.chdir(args.source)
    code, files = source_key(args.source)
    release = args.root if args.technical else args.root/"release"
    if sha256(release/"acceptance.json") != args.acceptance:
        raise ValueError("changed corpus")
    index = read(release/"acceptance.json")["windows_sha"]
    log("start", bands=args.bands, technical=args.technical, source=code, index=index,
        python=platform.python_version(), torch=torch.__version__, scipy=scipy.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), workers=args.workers)
    if args.technical:
        from .technical import localize
        localize(args.root, args.work)
    else:
        from .local_ssl import localize
        localize(args.root, args.work, args.acceptance, workers=6)
    results = []
    for band in args.bands:
        result = condition(args, band, index, code, files)
        if results:
            paired(results[0], result)
        results.append(result)
    errors = [str(p.relative_to(args.out)) for band in args.bands
              for p in (args.out/f"T{band}").glob("extract-error-*.json")]
    if errors:
        raise RuntimeError("training retained, retry extractions separately: "+str(errors))
    log("training_and_features_verified", bands=args.bands, technical=args.technical)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "root", "inputs", "work", "out", "models"):
        parser.add_argument(k, type=Path)
    parser.add_argument("acceptance")
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--bands", type=int, choices=BANDS, required=True, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", type=int, default=0)
    run(parser.parse_args())
