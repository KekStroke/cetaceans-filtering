"""One-pass decoding and allocation-local caching for all paired adaptation arms."""

from __future__ import annotations

import csv
import hashlib
import io
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch

from mmb.bandwidth import convert
from mmb.frozen import Fbank
from mmb.io import log, read, rows, sha256

TRAIN = 410400
VALID = 21600
N = TRAIN + VALID
SIZE = 40000
COUNT = 120
BATCH = 80
STEPS = 20000


def bounded(fn, items, threads):
    """Bound the number of simultaneously resident decoded files."""
    with ThreadPoolExecutor(threads) as pool:
        queue = deque()
        for item in items:
            queue.append(pool.submit(fn, item))
            if len(queue) >= threads + 1:
                yield queue.popleft().result()
        for task in queue:
            yield task.result()


def load_order(root, report):
    source = root / "release"
    opt = report / "v4_exposure"
    act = report / "v4_activity"
    proof = read(opt / "exposure.json")
    if (
        sha256(source / "windows.jsonl") != proof["windows"]
        or sha256(opt / "order.npz") != proof["order"]
        or sha256(act / "verified.json") != proof["selection"]
    ):
        raise IOError("training ledger mismatch")
    metadata = read(act / "verified.json")
    assert sha256(source / "parents.tsv") == metadata["parents_sha"]
    orders = dict(np.load(opt / "order.npz", allow_pickle=False))
    assert hashlib.sha256(orders["seed17"].astype("<i8")).hexdigest() == proof["seed17"]
    mappings = dict(A=np.arange(TRAIN, dtype=np.int32))
    ids = None
    for name, key in [("B", "sample"), ("RMS", "energy")]:
        path = act / (key + ".npz")
        if sha256(path) != metadata[key]:
            raise IOError("sampler")
        a = dict(np.load(path, allow_pickle=False))
        if ids is not None:
            assert np.array_equal(ids, a["identities"])
        ids = a["identities"]
        mappings[name] = a["mapping"]
    for u in orders.values():
        if u.shape != (STEPS, BATCH):
            raise ValueError("training shape")
        for mapping in mappings.values():
            if np.any(np.diff(np.sort(mapping[u], axis=1), axis=1) == 0):
                raise ValueError("duplicate in batch")
    byparent = defaultdict(list)
    roles = defaultdict(set)
    n = validation = 0
    for row in rows(source / "windows.jsonl"):
        key = row["parent_id"]
        roles[row["split"]].add(row["group_id"])
        if row["split"] == "train":
            assert int(row["window_id"][:15], 16) == ids[n]
            pos = n
            n += 1
        else:
            assert row["split"] == "validation"
            pos = TRAIN + validation
            validation += 1
        a = row["start_sample_32k"] - row["block_start_sample_32k"]
        assert a >= 0 and not a % 2
        byparent[key].append((pos, a // 2))
    if n != TRAIN or validation != VALID or roles["train"] & roles["validation"]:
        raise ValueError("role violation")
    with (source / "parents.tsv").open(encoding="utf8") as h:
        table = {r["parent_id"]: r for r in csv.DictReader(h, delimiter="\t")}
    if table.keys() != byparent.keys():
        raise ValueError("parents")
    inputs = [(root, table[k], items) for k, items in byparent.items()]
    return inputs, orders, mappings, proof


def decode(args):
    root, r, items = args
    path = root / r["relative_path"]
    assert root in path.resolve().parents
    b = path.read_bytes()
    if len(b) != int(r["master_bytes"]) or hashlib.sha256(b).hexdigest() != r["master_sha256"]:
        raise IOError("stored audio")
    wave, rate = sf.read(io.BytesIO(b), dtype="float32")
    if (
        rate != 32000
        or wave.ndim != 1
        or len(wave) != int(r["block_stop_sample_32k"]) - int(r["block_start_sample_32k"])
    ):
        raise ValueError("physical master")
    x = convert(wave, 32000, 16000)
    if max(a for _, a in items) + SIZE > len(x):
        raise ValueError("missing context")
    return items, x


@torch.no_grad()
def cache(inputs, teacher, host_budget):
    # Binary16 intermediates live only in host RAM for the lifetime of this allocation.
    gb = (N * 240 * 128 + N * COUNT * 768) * 2 / 2**30
    if host_budget < gb + 32:
        raise RuntimeError("insufficient memory for shared cache")
    log("cache_start", gib=gb, available=host_budget, parents=len(inputs))
    source = torch.empty((N, 240, 128), dtype=torch.float16)
    target = torch.empty((N, COUNT, 768), dtype=torch.float16)
    seen = np.zeros(N, np.uint8)
    stream = bounded(decode, inputs, 8)
    fbank = Fbank(True).cuda()
    pos = []
    batch = np.empty((BATCH, SIZE), dtype=np.float32)
    start = tick = time.monotonic()
    for n, (items, audio) in enumerate(stream, 1):
        for i, a in items:
            batch[len(pos)] = audio[a : a + SIZE]
            pos.append(i)
            if len(pos) == BATCH:
                index = torch.tensor(pos, dtype=torch.long)
                mel = fbank(torch.from_numpy(batch).cuda())[:, :240].to(torch.float16)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = teacher(mel.float())
                if not torch.isfinite(h).all() or h.shape != (BATCH, COUNT, 768):
                    raise FloatingPointError("invalid teacher output")
                source.index_copy_(0, index, mel.cpu())
                target.index_copy_(0, index, h.half().cpu())
                seen[pos] += 1
                pos.clear()
        if n == 1 or time.monotonic() - tick >= 55:
            tick = time.monotonic()
            log("cache", parents=n, windows=int(seen.sum()), seconds=tick - start, errors=0)
    if pos or not np.all(seen == 1):
        raise ValueError("data coverage")
    log("cache_ready", n=N, seconds=time.monotonic() - start, gib=gb)
    return source, target
