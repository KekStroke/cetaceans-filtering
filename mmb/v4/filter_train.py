"""Train a ranker, seal two matched draws, and adapt the same teacher to each."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch

from mmb.io import log, read, reserve, rows, save, sha256

from . import distill as ssl
from . import filter_draw as draw
from . import filter_model as ranker
from . import scale_train as scale
from .distill_data import BATCH, COUNT, STEPS, load_order
from .distill_transfer import Transfer
from .filter_roles import ARMS, BASE, SIZE, TARGET, TOTAL, TRAIN, require


def inputs_and_layout(args, root, report):
    m = args.roles
    require(sha256(m / "verified.json") == args.identity, "role receipt")
    proof = read(m / "verified.json")
    for f, k in (("parents.jsonl", "roster"), ("roles.npz", "index"), ("groups.jsonl", "groups")):
        require(sha256(m / f) == proof[k], k)
    extra, release = scale.ledger(args.extension, proof["extension"], args.prior)
    inputs, _, _, src = load_order(root, report)
    require(src["windows"] == proof["base"], "source universe")
    layout = dict(np.load(m / "roles.npz", allow_pickle=False))
    require(
        set(layout) == {"parent", "frame", "group", "label"}
        and all(len(t) == TOTAL for t in layout.values()),
        "layout",
    )
    roster = list(rows(m / "parents.jsonl"))
    keys = [e["key"] for e in roster]
    names = [e["label"] for e in rows(m / "groups.jsonl")]
    require(
        len(names) == proof["active_groups"] and len(keys) == len(set(keys)) == proof["parents"],
        "parent table",
    )
    serial = {k: i for i, k in enumerate(keys)}
    pi = layout["parent"]
    frames = layout["frame"]
    count = 0
    for _, r, items in inputs:
        ix, off = np.asarray(items, dtype=np.int64).T
        require(
            (pi[ix] == serial[r["parent_id"]]).all()
            and (frames[ix] * 2 == off * 2 + int(r["block_start_sample_32k"])).all(),
            "old coordinates",
        )
        count += len(ix)
    require(count == BASE, "original duration")
    stop = TOTAL
    for e in extra:
        n = 2 * len(e["slots"])
        if e["role"] == "train":
            e["pos"] = count
            sl = slice(count, count + n)
            frame = (np.asarray(e["frames"], np.int64)[:, None] + [0, SIZE]).ravel()
            require(
                (pi[sl] == serial[e["id"]]).all() and np.array_equal(frame, frames[sl]),
                "extension coordinates",
            )
            count += n
        else:
            require(e["role"] == "validation", "reserve role")
            e["pos"] = stop
            stop += n
    require(count == TOTAL and stop == 1440000, "duration")
    require(
        (layout["group"][TRAIN:BASE] < 0).all() and (layout["label"][TRAIN:] == 0).all(),
        "role array",
    )
    log("ranking_inputs", slots=count, reserved=stop - count, parents=len(keys), errors=0)
    return extra, inputs, layout, roster, names, proof, stop


class Fingerprints:
    def __init__(self, n):
        self.ids = np.empty(n, dtype="V32")
        self.good = np.zeros(n, bool)
        self.seen = np.zeros(n, np.uint8)

    def observe(self, wave, slots):
        ids = np.asarray(slots, dtype=np.int64)
        self.ids[ids], self.good[ids] = draw.hashes(wave)
        self.seen[ids] += 1

    def reserves(self, ext, extra):
        for items, wave in scale.read_legacy(ext, extra, role="validation"):
            ix = [k for k, _ in items]
            require(min(ix) >= TOTAL, "reserve position")
            self.observe(wave.reshape(len(ix), SIZE), ix)
        require(
            (self.seen[TOTAL:] == 1).all() and not self.seen[:TOTAL].any(),
            "incomplete identity check",
        )


def validate_roles(layout, roster, names, g, y):
    require(np.sum(g >= 0) >= TARGET and not ((g >= 0) & (y > 0)).any(), "unaligned roles")
    parents = layout["parent"]
    allowed = [e["role"] for e in roster]
    require(all(allowed[j] == "candidate" for j in np.unique(parents[g >= 0])), "non-pool audio")
    for label, n, d, role in [(1, 200, 10, "filter_fit"), (3, 40, 5, "filter_dev")]:
        p = np.flatnonzero(y == label)
        u = np.flatnonzero(y == label + 1)
        days = {roster[i]["day"] for i in np.unique(parents[p])}
        require(
            all(allowed[j] == role for j in np.unique(parents[np.concatenate((p, u))])),
            "wrong fitting role",
        )
        require(len(p) >= n and len(days) >= d and len(u) >= len(p), "post-QC support")
    lookup = {n: j for j, n in enumerate(names)}
    mapping = np.asarray([lookup.get(e["group"], -1) for e in roster])
    require(np.array_equal(mapping[parents[g >= 0]], g[g >= 0]), "group alignment")


def sentinel(path, net, out, finger, expected):
    # The external references cannot change the already committed ranking.
    file = path / "sentinel.npy"
    require(sha256(file) == expected["digest"], "external integrity")
    x = np.load(file, allow_pickle=False, mmap_mode="c")
    require(x.shape == (1600, SIZE), "sentinel shape")
    raw = np.empty(len(x), np.float32)
    model_input = []
    for j in range(0, len(x), 80):
        current = x[j : j + 80]
        model_input.append(ranker.wave_fbank(current, "cuda").cpu())
    ids, ok = draw.hashes(x)
    _, inverse, n = np.unique(ids, return_inverse=True, return_counts=True)
    matches = np.isin(ids, np.unique(finger.ids)) | (~ok) | (n[inverse.reshape(-1)] > 1)
    raw[:] = ranker.predict(net, torch.cat(model_input), np.arange(len(x)))
    np.savez(out / "external.npz", logits=raw, overlap=matches, signatures=ids)
    return dict(collisions=int(matches.sum()), output=sha256(out / "external.npz"), source=expected)


def apply_ranker(args, store, dest, out, layout, roster, names, proof, cache, finger):
    g, y, stats = draw.clean(layout["group"], layout["label"], finger.ids, finger.good)
    validate_roles(layout, roster, names, g, y)
    log("ranking_qualified", fit=np.bincount(y).tolist(), n=int((g >= 0).sum()), qc=stats, errors=0)
    np.savez_compressed(out / "accepted.npz", label=y)
    claims = dict(
        identity=args.identity,
        accepted=sha256(out / "accepted.npz"),
        model_code=sha256(Path(ranker.__file__)),
        draw_code=sha256(Path(draw.__file__)),
        design=args.design,
    )
    net, receipt = ranker.fit(cache, y, layout["parent"], roster, out, store / "selector", claims)
    pool = np.flatnonzero(g >= 0)
    values = np.full(len(y), np.nan, np.float32)
    values[pool] = ranker.predict(net, cache, pool)
    require(np.ptp(values[pool]) > 1e-6, "degenerate pool")
    limits = dict(claims, selector=receipt["checksum"], report=sha256(out / "detector.json"))
    arms, selection = draw.commit(dest, layout, roster, names, g, finger.ids, values, stats, limits)
    lock = sha256(dest / "locked.json")
    save(out / "selection.json", dict(sha256=lock, **selection))
    external = sentinel(args.roles, net, out, finger, proof["external"])
    save(out / "external.json", external)
    log("external_scored", collisions=external["collisions"], errors=0)
    return arms, selection, lock


def train_ssl(args, arms, selection, lock, cache, store, out, report):
    create, digest = ssl.initialized(args.local)
    data = scale.Online(cache, create().eval().requires_grad_(False))
    sample = np.sort(arms[ARMS[0]][:BATCH])
    parity = data.proof(sample, sample.copy())
    probe = Transfer(report / "v3_controls")
    recipe = dict(
        teacher=digest,
        selection=lock,
        teacher_parity=parity,
        identity=args.identity,
        design=args.design,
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
    for k in ARMS:
        config = dict(recipe, name=k, arm=k, exposure=selection["arms"][k])
        run = ssl.train(
            create, config, data, scale.permutation(TARGET, 17), arms[k], store, out, probe
        )
        require(
            run["config"]["distinct"] == TARGET and run["config"]["examples"] == 1600000, "exposure"
        )
        for earlier in done.values():
            require(
                earlier["control"] == run["control"]
                and earlier["config"]["order"] == run["config"]["order"],
                "unpaired",
            )
        done[k] = run
        save(out / "verified.json", done)
        gc.collect()
        torch.cuda.empty_cache()
    log("filtered_ssl_complete", arms=list(done), selection=lock, errors=0)


def main():
    parser = argparse.ArgumentParser()
    for field in ("local", "extension", "prior", "roles"):
        parser.add_argument(field, type=Path)
    for field in ("identity", "design"):
        parser.add_argument(field)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    require(
        torch.cuda.device_count() == 1
        and "A100" in torch.cuda.get_device_name(0)
        and torch.cuda.is_bf16_supported(),
        "one A100",
    )
    base = Path(os.environ["MMB_Y"])
    report = base / "reports/marine-mammal-bench"
    job = os.environ["MMB_JOB"]
    root = base / "datasets/marine-mammal-bench"
    store = base / "models/marine-mammal-bench/runs" / job
    dest = root / job
    out = Path(os.environ["MMB_OUT"])
    log(
        "rank_start",
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        free=reserve(out, 16 * 2**30),
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        seed=17,
        identity=args.identity,
    )
    require(not dest.exists() and (not store.exists() or not any(store.iterdir())), "no overwrite")
    extra, inputs, index, roster, names, proof, n = inputs_and_layout(
        args, root / "ssl300-random-v2", report
    )
    with torch.no_grad():
        tiny = ranker.Detector().cuda().eval()
        sample = tiny(torch.randn(3, 240, 128, device="cuda"))
        require(sample.shape == (3,) and sample.isfinite().all().item(), "detector self-check")
        del tiny
    finger = Fingerprints(n)
    finger.reserves(args.extension, extra)
    cache = scale.prepare(inputs, args.extension, extra, TOTAL, observer=finger.observe)
    require((finger.seen == 1).all(), "hash coverage")
    arms, selection, lock = apply_ranker(
        args, store, dest, out, index, roster, names, proof, cache, finger
    )
    torch.backends.cudnn.deterministic = False
    train_ssl(args, arms, selection, lock, cache, store, out, report)


if __name__ == "__main__":
    main()
