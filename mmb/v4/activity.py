"""Offline, label-free window scores and a fixed, replayable sampler for the SSL control."""

from __future__ import annotations

import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal

from mmb.io import log, read, rows, save, sha256

METRICS = ["rms_db", "band_peak_db", "line_contrast_db", "flux", "transient_db", "silence"]
NAMES = METRICS[:5]
LIMIT = 80_000


def features(x, sr=32000, *, frames=100):
    """One row per slot. The primary selection has 100 frames, the 0.5 s diagnostic 20."""
    assert (
        frames in (100, 20)
        and sr in (32000, 16000)
        and x.ndim == 2
        and x.shape[1] == frames * (sr // 40)
    )
    high = frames * 95 // 100 - 1
    p90 = frames * 90 // 100 - 1
    if sr == 32000:
        x = signal.resample_poly(x, 1, 2, axis=1)
    x = x - x.mean(1, keepdims=True)
    wave = x.reshape(len(x), frames, 400)
    p = np.abs(fft.rfft(wave * np.hanning(400).astype(np.float32), axis=-1, workers=1)) ** 2
    bands = np.add.reduceat(p[:, :, 1:190], [0, 4, 12, 24, 49, 99], axis=2)
    eps = np.float32(1e-15)
    power = (wave**2).mean(2)
    avg = power.mean(1)
    # The 95th percentile suppresses single clicks from clipping or jumps.
    upper = np.partition(bands, high, axis=1)[:, high, :]
    level = 10 * np.log10(eps + upper)
    lines = 10 * np.log10((eps + p[:, :, 2:190].max(2)) / (eps + p[:, :, 2:190].mean(2)))
    tonal = np.partition(lines, p90, axis=1)[:, p90]
    changes = np.maximum(np.diff(np.sqrt(bands / (bands.sum(2, keepdims=True) + eps)), axis=1), 0.0)
    flux = np.partition(np.linalg.norm(changes, axis=2), p90, axis=1)[:, p90]
    peak = 10 * np.log10((eps + power.max(1)) / (eps + np.median(power, axis=1)))
    rms = 10 * np.log10(eps + avg)
    # Constant zero audio cannot win from a numerical feature.
    z = np.column_stack((rms, level.max(1), tonal, flux, peak, rms < -90))
    assert np.isfinite(z).all()
    return z.astype(np.float32)


def worker(task):
    root, meta, items = task
    rel = Path(meta["relative_path"])
    path = root / rel
    assert (
        path.resolve() == path and root in path.parents and path.name == meta["parent_id"] + ".flac"
    )
    assert (
        path.stat().st_size == int(meta["master_bytes"]) and sha256(path) == meta["master_sha256"]
    )
    result = np.empty((len(items), len(METRICS)), np.float32)
    with sf.SoundFile(path) as f:
        assert f.samplerate == 32000 and f.channels == 1 and f.subtype == "PCM_24"
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            data = []
            for _, pos in batch:
                assert 0 <= pos and pos + LIMIT <= len(f)
                if f.tell() != pos:
                    f.seek(pos)
                data.append(f.read(LIMIT, dtype="float32"))
            result[start : start + len(batch)] = features(np.stack(data))
    return [i for i, _ in items], result


def normalize(X):
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    den = np.maximum(1.4826 * mad, [1.0, 1.0, 0.5, 0.01, 1.0])
    return np.clip((X - med) / den, -4, 4)


def select(z, groups, seed=17, energy=False):
    """Preserve every position and its group, but remap half the audio addresses."""
    rng = np.random.default_rng(seed)
    mapping = np.arange(len(z), dtype=np.int32)
    scores = np.full(len(z), np.nan, dtype=np.float32)
    active = np.zeros(len(z), bool)
    targeted = np.zeros(len(z), bool)
    extra = 0
    for k, items in sorted(groups.items()):
        idx = np.array(items, dtype=np.int32)
        # Within deployment/group normalization. Two level terms together count once.
        scores[idx] = normalize(z[idx, :5]) @ np.array([0.1, 0.1, 0.3, 0.25, 0.25])
        if energy:
            scores[idx] = normalize(z[idx, :5])[:, 0]
        scores[idx[z[idx, -1] > 0]] = -5
        n = len(idx)
        take, extra = divmod(n + extra, 2)
        pool = idx[np.argsort(-scores[idx], kind="stable")[: (n + 3) // 4]]
        active[pool] = True
        slots = rng.permutation(idx)[:take]
        targeted[slots] = True
        # Balanced cycles avoid unconstrained repeats even in tiny strata.
        mapping[slots] = np.concatenate([rng.permutation(pool), rng.permutation(pool)])[:take]
        assert np.isin(mapping[idx], idx).all()
    counts = np.bincount(mapping, minlength=len(mapping))
    assert counts.max() <= 3 and np.isfinite(scores).all()
    assert targeted.sum() == len(mapping) // 2 and np.all(active[mapping[targeted]])
    return mapping, scores, active, targeted


def describe(z, scores, active, index):
    x = z[index]
    return dict(
        n=len(index),
        unique=int(len(np.unique(index))),
        active_fraction=float(active[index].mean()),
        mean_score=float(scores[index].mean()),
        means=dict(zip(METRICS, map(float, x.mean(0, dtype=np.float64)))),
        medians=dict(zip(METRICS, map(float, np.median(x, axis=0)))),
    )


def run(root, out, workers):
    start = time.monotonic()
    f = root / "release"
    proof = read(f / "acceptance.json")
    assert proof["roles"] == dict(train=410400, validation=21600)
    for name, key in (("windows.jsonl", "windows_sha"), ("parents.tsv", "parents_sha")):
        assert sha256(f / name) == proof[key]
    with (f / "parents.tsv").open(encoding="utf8") as h:
        parents = {r["parent_id"]: r for r in csv.DictReader(h, delimiter="\t")}
    assert len(parents) == 5189
    groups = defaultdict(list)
    family = defaultdict(list)
    byparent = defaultdict(list)
    ids = []
    val = set()
    for r in rows(f / "windows.jsonl"):
        if r["split"] == "validation":
            val.add(r["group_id"])
            continue
        assert r["split"] == "train" and r["n_samples_32k"] == LIMIT
        i = len(ids)
        groups[r["group_id"]].append(i)
        family[r["family"]].append(i)
        byparent[r["parent_id"]].append((i, r["start_sample_32k"] - r["block_start_sample_32k"]))
        ids.append(r["window_id"])
    assert (
        len(ids) == len(set(ids)) == 410400
        and len(groups) == 1238
        and len(val) == 115
        and not set(groups) & val
    )
    log("score_inputs", groups=len(groups), n=len(ids), parents=len(byparent), workers=workers)
    z = np.full((len(ids), len(METRICS)), np.nan, dtype=np.float32)
    t = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs = {pool.submit(worker, (root, parents[k], v)): k for k, v in byparent.items()}
        count = 0
        for j, h in enumerate(as_completed(fs), 1):
            ix, stats = h.result()
            z[ix] = stats
            count += len(ix)
            if j == 1 or time.monotonic() - t > 55:
                t = time.monotonic()
                log("score_progress", done=j, total=len(fs), windows=count, errors=0)
    assert np.isfinite(z).all()
    mapping, scores, active, targeted = select(z, groups)
    index = np.arange(len(ids))
    hist = np.bincount(np.bincount(mapping, minlength=len(ids))).tolist()
    rootid = np.array([int(x[:15], 16) for x in ids], dtype=np.int64)
    assert len(np.unique(rootid)) == len(mapping)
    np.savez(
        out / "sample.npz", mapping=mapping, identities=rootid, active=active, targeted=targeted
    )
    np.savez_compressed(out / "stats.npz", scores=scores, metrics=z)
    em, es, ea, et = select(z, groups, energy=True)
    assert np.array_equal(targeted, et)
    np.savez(out / "energy.npz", mapping=em, identities=rootid, active=ea, targeted=et)
    info = dict(
        energy=sha256(out / "energy.npz"),
        version="activity-v1",
        seed=17,
        windows_sha=proof["windows_sha"],
        parents_sha=proof["parents_sha"],
        sample=sha256(out / "sample.npz"),
        stats=sha256(out / "stats.npz"),
        metrics=METRICS,
        slots=len(ids),
        groups=len(groups),
        validation_unchanged=True,
        histogram=hist,
        summary={},
        seconds=round(time.monotonic() - start, 1),
    )
    for group, sub in dict(family, all=index).items():
        ix = np.array(sub)
        info["summary"][group] = {
            "A": describe(z, scores, active, ix),
            "B": describe(z, scores, active, mapping[ix]),
            "energy": describe(z, scores, active, em[ix]),
            "energy_top_share": float(ea[em[ix]].mean()),
            "energy_top_in_B": float(ea[mapping[ix]].mean()),
        }
    save(out / "verified.json", info)
    log("activity_done", seconds=info["seconds"], sample=info["sample"], histogram=hist, errors=0)


if __name__ == "__main__":
    run(
        Path(os.environ["MMB_Y"]) / "datasets/marine-mammal-bench/ssl300-random-v2",
        Path(os.environ["MMB_OUT"]),
        int(os.environ["MMB_CPU"]),
    )
