"""Rank one new stratum in a bounded buffer and retain only positions of the top k."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import time
from heapq import heappush, heapreplace
from pathlib import Path

import torch

from mmb.io import log, save, sha256, write_rows

from .filter_model import restore, stream
from .filter_roles import RATE, SIZE, require


def top_k(records, k):
    """O(k) stored metadata. A deterministic tie key for previously unseen files."""
    require(isinstance(k, int) and k > 0, "quota")
    best = []
    seen = 0
    last = time.monotonic()
    for row in records:
        file = row["file"]
        first = row["first_frame"]
        score = float(row["logit"])
        require(
            first >= 0 and first % SIZE == 0 and row["frames"] == SIZE and math.isfinite(score),
            "invalid score",
        )
        tie = hashlib.sha256(f"2027/{file}/{first}".encode("utf-8")).digest()
        entry = (score, tie, seen, row)
        if len(best) < k:
            heappush(best, entry)
        elif entry > best[0]:
            heapreplace(best, entry)
        seen += 1
        if time.monotonic() - last >= 55:
            log("stream_rank", seen=seen, retained=len(best), seconds=seen * SIZE / RATE, errors=0)
            last = time.monotonic()
    require(seen >= k, "fewer complete windows than requested")
    return [record for _, _, _, record in sorted(best, reverse=True)], seen


def main():
    ap = argparse.ArgumentParser(description="Select one quota from streams of mono 16 kHz audio")
    ap.add_argument("weights", type=Path)
    ap.add_argument("sha256")
    ap.add_argument("quota", type=int)
    ap.add_argument("output", type=Path, help="new directory for positions and receipt")
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    paths = args.inputs
    require(not args.output.exists() and 0 < args.batch <= 128 and args.quota > 0, "settings")
    require(
        len({p.name for p in paths}) == len(paths)
        and len({p.resolve() for p in paths}) == len(paths),
        "ambiguous files",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = restore(args.weights, args.sha256, args.device)
    threads = dict(
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        limits={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    log(
        "stream_begin",
        device=args.device,
        batch=args.batch,
        k=args.quota,
        files=len(paths),
        **threads,
    )
    start = time.monotonic()
    source = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}
    result, n = top_k(stream(paths, model, args.device, args.batch), args.quota)
    require(
        all(source[p.name] == (p.stat().st_size, p.stat().st_mtime_ns) for p in paths),
        "input modified",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    digest = write_rows(args.output / "top.jsonl", result)
    record = dict(
        positions=digest,
        windows=n,
        requested=args.quota,
        minimum=result[-1]["logit"],
        sample_rate=RATE,
        window_samples=SIZE,
        model=sha256(args.weights),
        inputs=source,
        device=args.device,
        batch=args.batch,
        threads=threads,
        seconds=time.monotonic() - start,
        tie="sha256(2027/file/first_frame)",
    )
    require(record["model"] == args.sha256, "weights modified")
    save(args.output / "receipt.json", record)
    log("rank_complete", windows=n, retained=args.quota, digest=digest, errors=0)


if __name__ == "__main__":
    main()
