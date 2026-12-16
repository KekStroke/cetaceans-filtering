"""Nested controls with equal source mix and exposure at two different pool sizes.

The additional inputs are read from verified contiguous packs. Nothing is
decompressed to persistent storage. Teacher targets are computed on demand.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mmb.frozen import Fbank
from mmb.io import log, read, reserve, rows, save, sha256

from . import distill as ssl
from .distill_data import (
    BATCH,
    COUNT,
    SIZE,
    STEPS,
    TRAIN,
    VALID,
    N,
    bounded,
    decode,
    load_order,
)
from .distill_transfer import Transfer


def ledger(root, expected, prior=None):
    if sha256(root / "checked.json") != expected:
        raise ValueError("wrong scale release")
    receipt = read(root / "checked.json")
    if receipt["parents"] != sha256(root / "selected.jsonl"):
        raise ValueError("selection has changed")
    entries = list(rows(root / "selected.jsonl"))
    offsets = Counter()
    budget = Counter()
    dates = defaultdict(set)
    caps = Counter()
    indexes = set()
    for r in entries:
        key = r["pack"]
        if Path(key).name != key or key not in receipt["packs"] or offsets[key] != r["offset"]:
            raise ValueError("shard layout")
        offsets[key] += r["bytes"]
        if r["id"] in indexes or len(r["slots"]) != len(r["frames"]):
            raise ValueError("parent identity")
        indexes.add(r["id"])
        if r["role"] not in ("train", "validation") or r["slots"] != sorted(set(r["slots"])):
            raise ValueError("unexpected role or repeated segment")
        if not 0 <= min(r["slots"]) <= max(r["slots"]) < r["n"]:
            raise ValueError("out of range")
        budget[r["family"] + "/" + r["role"]] += len(r["slots"]) * 2
        dates[r["family"], r["role"]].add(dt.date.fromisoformat(r["day"]))
        caps[r["family"], r["station"], r["day"]] += 2 * len(r["slots"])
        if r["role"] == "validation" and not r["validation_ok"]:
            raise ValueError("calendar conflict")
    if (
        len(entries) != receipt["files"]
        or sum(offsets.values()) != receipt["bytes"]
        or dict(budget) != receipt["windows"]
        or max(caps.values()) > 7200
    ):
        raise ValueError("coverage mismatch")
    for family in {r["family"] for r in entries}:
        val = dates[family, "validation"]
        if any(t + dt.timedelta(days=d) in val for t in dates[family, "train"] for d in (-1, 0, 1)):
            raise ValueError("embargo")
        if budget[family + "/train"] != 19 * budget[family + "/validation"]:
            raise ValueError("unexpected proportions")
    if prior is not None:
        from .assemble import assemble

        locations = assemble(prior, root, expected)
        for r in entries:
            r["_path"], r["_offset"] = locations[r["id"]]
    else:
        for name, digest in sorted(receipt["packs"].items()):
            file = root / name
            if file.is_symlink() or file.stat().st_size != offsets[name] or sha256(file) != digest:
                raise ValueError("bad transferred shard")
    log(
        "additional_verified",
        files=len(entries),
        hours=sum(budget.values()) / 1440,
        windows=budget,
        errors=0,
    )
    return entries, receipt


def allocate(inputs, extra):
    sizes = defaultdict(list)
    groups = {}
    for _, p, items in inputs:
        ix = [i for i, _ in items if i < TRAIN]
        if ix:
            name = "original/" + p["family"]
            groups[p["parent_id"]] = (name, p["group_id"], np.array(ix))
            sizes[name].extend(ix)
    if sorted(i for a in sizes.values() for i in a) != list(range(TRAIN)):
        raise ValueError("old order")
    n = N
    for p in extra:
        if p["role"] == "train":
            stop = n + len(p["slots"]) * 2
            name = "additional/" + p["family"]
            groups[p["id"]] = (name, p["station"] + "/" + p["day"], np.arange(n, stop))
            sizes[name].extend(range(n, stop))
            p["pos"] = n
            n = stop
    return sizes, groups, n


def nested(sizes, small=TRAIN, seed=2027):
    """Largest remainder with seeded uniform sampling within version and family."""
    rng = np.random.default_rng(seed)
    n = sum(map(len, sizes.values()))
    if small >= n:
        raise ValueError("not an extension")
    quota = {k: len(v) * small // n for k, v in sizes.items()}
    priority = sorted(sizes, key=lambda k: (-(len(sizes[k]) * small % n), k))
    for k in priority[: small - sum(quota.values())]:
        quota[k] += 1
    subset = np.concatenate(
        [rng.choice(np.asarray(sizes[k]), size=quota[k], replace=False) for k in sorted(sizes)]
    )
    full = np.concatenate([np.asarray(sizes[k]) for k in sorted(sizes)])
    assert len(set(full.tolist())) == n and len(np.unique(subset)) == small
    assert not np.setdiff1d(subset, full).size
    return np.sort(subset), np.sort(full)


def permutation(n, seed):
    """Whole sweeps without replacement. Each sweep ends on an update boundary."""
    draws = BATCH * STEPS
    if n % BATCH:
        raise ValueError("incomplete sweep")
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range((draws + n - 1) // n)])[
        :draws
    ].reshape(STEPS, BATCH)


def describe(indices, groups, total):
    keep = np.zeros(total, np.uint8)
    keep[indices] = 1
    strata = Counter()
    parents = Counter()
    support = defaultdict(set)
    for _, (name, group, slots) in groups.items():
        n = int(keep[slots].sum())
        if n:
            strata[name] += n
            parents[name] += 1
            support[name].add(group)
    if sum(strata.values()) != len(indices) or keep[TRAIN:N].any():
        raise ValueError("invalid exposure")
    return dict(
        count=len(indices),
        hours=len(indices) / 1440,
        windows=dict(strata),
        parents=dict(parents),
        groups={k: len(v) for k, v in support.items()},
        indices=hashlib.sha256(indices.astype("<i8")).hexdigest(),
    )


def read_legacy(root, entries, *, role="train"):
    """At most one legacy parent in compressed form plus 120 s of decoded audio."""
    for r in entries:
        if r["role"] != role:
            continue
        with r.get("_path", root / r["pack"]).open("rb") as h:
            h.seek(r.get("_offset", r["offset"]))
            b = h.read(r["bytes"])
        if hashlib.sha256(b).hexdigest() != r["packed_sha"]:
            raise ValueError("pack member")
        with sf.SoundFile(io.BytesIO(b)) as f:
            if (len(f), f.samplerate, f.channels, f.subtype) != (
                r["n"] * 80000,
                16000,
                1,
                "PCM_16",
            ):
                raise ValueError("invalid parent")
            slots = r["slots"]
            for j in range(0, len(slots), 24):
                ids = slots[j : j + 24]
                if ids[-1] - ids[0] + 1 == len(ids):
                    f.seek(ids[0] * 80000)
                    x = f.read(80000 * len(ids), dtype="float32")
                else:
                    x = np.empty(80000 * len(ids), dtype=np.float32)
                    for i, slot in enumerate(ids):
                        f.seek(slot * 80000)
                        x[i * 80000 : (i + 1) * 80000] = f.read(80000, dtype="float32")
                start = r["pos"] + 2 * j
                yield [(i + start, i * SIZE) for i in range(len(ids) * 2)], x


@torch.no_grad()
def prepare(inputs, root, entries, total, *, observer=None):
    need = total * 240 * 128 * 2 / 2**30
    if ssl.memory_limit() < need + 48:
        raise ValueError("RAM budget")
    start = last = time.monotonic()
    log("scale_cache_build", windows=total, size_gib=need, free_gib=ssl.memory_limit())
    matrix = torch.empty((total, 240, 128), dtype=torch.float16)
    marks = np.zeros(total, np.int8)
    fbank = Fbank(True).cuda()
    wave = np.empty((BATCH, SIZE), np.float32)
    pos = []
    count = 0
    for name, stream in [
        ("v3", bounded(decode, inputs, 8)),
        ("extension", read_legacy(root, entries)),
    ]:
        for items, x in stream:
            for index, offset in items:
                if marks[index]:
                    raise ValueError("slot collision")
                marks[index] = 1
                wave[len(pos)] = x[offset : offset + SIZE]
                pos.append(index)
                if len(pos) == BATCH:
                    if observer is not None:
                        observer(wave, pos)
                    features = fbank(torch.from_numpy(wave).cuda())[:, :240].half().cpu()
                    matrix.index_copy_(0, torch.tensor(pos, dtype=torch.long), features)
                    count += BATCH
                    pos.clear()
            if time.monotonic() - last >= 55:
                last = time.monotonic()
                log(
                    "scale_cache",
                    source=name,
                    n=count,
                    total=total,
                    seconds=last - start,
                    errors=0,
                    rss_mb=__import__("resource").getrusage(0).ru_maxrss // 1024,
                    disk_gib=__import__("shutil").disk_usage(os.environ["TMPDIR"]).free // 2**30,
                )
    if count != total or not np.all(marks == 1) or pos:
        raise ValueError("cache coverage")
    log("scale_cache_done", n=count, seconds=time.monotonic() - start, errors=0)
    return matrix


def target_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes(order="C")).hexdigest()


class Online:
    def __init__(self, mel, teacher):
        self.mel = mel
        self.teacher = teacher.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, ix):
        idx = torch.as_tensor(np.asarray(ix, dtype=np.int64))
        batch = self.mel.index_select(0, idx).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            full = self.teacher(batch.float()).half()
        return batch, full

    def proof(self, small, large):
        # Identical anchors and their order in each condition. Check that
        # the online path equals the CPU-cached targets at their stored precision.
        keys = small[:BATCH]
        assert np.all(large[np.searchsorted(large, keys)] == keys)
        batch, full = self(keys)
        cached = full.cpu().cuda()
        x, y = self(large[np.searchsorted(large, keys)])
        torch.testing.assert_close(x, batch, rtol=0, atol=0)
        torch.testing.assert_close(y, cached, rtol=0, atol=0)
        if not torch.isfinite(y).all() or y.shape != (BATCH, COUNT, 768):
            raise ValueError("teacher proof")
        # Encoder outputs can have a transposed stride. Hash their logical
        # row-major order, independent of the GPU memory layout.
        return target_digest(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("extension", type=Path)
    p.add_argument("receipt")
    p.add_argument(
        "--prior", type=Path, help="Verified base inventory for streaming a logical extension"
    )
    p.add_argument("--arms", nargs="+", choices=["small", "full"], default=["small", "full"])
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if (
        torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()
        or "A100" not in torch.cuda.get_device_name()
        or not args.extension.is_absolute()
        or not args.local.is_absolute()
    ):
        raise ValueError("device or inputs")
    base = Path(os.environ["MMB_Y"])
    report = base / "reports/marine-mammal-bench"
    root = base / "datasets/marine-mammal-bench/ssl300-random-v2"
    models = base / "models/marine-mammal-bench/runs" / os.environ["MMB_JOB"]
    out = Path(os.environ["MMB_OUT"])
    log(
        "scale_started",
        free=reserve(out, 12 * 2**30),
        device=torch.cuda.get_device_name(),
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        version=str(torch.__version__),
    )
    extra, release = ledger(args.extension, args.receipt, args.prior)
    inputs, _, _, source = load_order(root, report)
    # Derive maximum group exposure from the actual selected intervals. An
    # early packing receipt repeated a group key in its display-only maximum.
    by_recorder = Counter()
    days = defaultdict(set)
    strata = Counter()
    for r in extra:
        by_recorder[r["family"], r["station"], r["day"]] += 5 * len(r["slots"])
        tag = r["family"] + "/" + r["role"]
        days[tag].add(r["day"])
        strata[tag] += 1
    maximum = max(by_recorder.values())
    legacy = isinstance(release["maximum"], list)
    if (
        (not legacy and maximum != release["maximum"])
        or maximum > 18000
        or len(by_recorder) != release["groups"]
    ):
        raise ValueError("incorrect station/day count or cap")
    save(
        out / "population_audit.json",
        dict(
            release=args.receipt,
            maximal_group_seconds=maximum,
            supersedes_display=legacy,
            files=dict(strata),
            independent_days={k: len(s) for k, s in days.items()},
            windows=release["windows"],
            verified_bytes=release["bytes"],
            groups=len(by_recorder),
        ),
    )
    sizes, groups, total = allocate(inputs, extra)
    small, full = nested(sizes)
    if total - VALID != len(full) or len(full) != TRAIN + sum(
        n for k, n in release["windows"].items() if k.endswith("/train")
    ):
        raise ValueError("exposure mismatch")
    branch = {"small": small, "full": full}
    metadata = {k: describe(v, groups, total) for k, v in branch.items()}
    np.savez(out / "populations.npz", **branch)
    save(
        out / "support.json",
        dict(
            arms=metadata,
            extension=args.receipt,
            original=source,
            populations=sha256(out / "populations.npz"),
        ),
    )
    log("nested_verified", hours=[len(u) / 1440 for u in branch.values()], validation=VALID / 1440)
    create, digest = ssl.initialized(args.local)
    teacher = create().eval().requires_grad_(False)
    data = Online(prepare(inputs, args.extension, extra, total), teacher)
    proof = data.proof(small, full)
    verify = Transfer(report / "v3_controls")
    recipe = dict(
        teacher=digest,
        support=sha256(out / "support.json"),
        teacher_parity=proof,
        seed=17,
        subset_seed=2027,
        torch=str(torch.__version__),
        total=STEPS,
        batch=BATCH,
        mask=ssl.HIDDEN,
        tokens=COUNT,
        warmup=ssl.WARM,
        max_lr=ssl.MAXLR,
        weight_decay=0.01,
        cache="fp16 filterbanks, online fp16 targets",
        amp="bf16",
        device=torch.cuda.get_device_name(0),
        source=sha256(Path(__file__)),
        engine=sha256(Path(ssl.__file__)),
    )
    save(out / "recipe.json", recipe)
    done = {}
    for name in args.arms:
        config = dict(recipe, name=name, arm=name, exposure=metadata[name])
        index = branch[name]
        order = permutation(len(index), recipe["seed"])
        result = ssl.train(create, config, data, order, index, models, out, verify)
        if any(t["control"] != result["control"] for t in done.values()):
            raise ValueError("mask mismatch")
        done[name] = result
        save(out / "verified.json", done)
    log("scale_complete", arms=args.arms, errors=0)


if __name__ == "__main__":
    main()
