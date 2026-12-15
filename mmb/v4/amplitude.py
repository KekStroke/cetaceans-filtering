"""Does amplitude affect the usefulness of the frozen indicator?

This descriptive check never writes a training split, threshold or sampling weight.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256

TEST = 9600
TRAIN = 410400
SAMPLES = 60000
BLOCK = 32
TOLERANCE = 0.0001
CUTS = (0.1, 0.5, 0.9)


def normalize(x):
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("malformed input batch")
    power = np.sqrt(np.mean(np.square(x.astype(np.float64)), axis=1))
    crest = np.max(np.abs(x), axis=1)
    gain = np.minimum(
        np.minimum(100, 10 ** (-24 / 20) / np.maximum(power, 1e-12)),
        0.98 / np.maximum(crest, 1e-12),
    )
    gain[power == 0] = 1
    y = x * gain.astype(np.float32)[:, None]
    return y, power, gain


def matched_ids(ids, marks):
    pos, other = ids[marks], ids[~marks]
    if len(pos) == 0 or len(other) < len(pos) or len(np.unique(ids)) != len(ids):
        raise ValueError("sampling support")
    comparison = np.sort(np.random.default_rng(2027).choice(other, size=len(pos), replace=False))
    return np.sort(np.r_[pos, comparison]), pos


def count_hits(values, indices, cut):
    selected = indices[values[indices] >= cut]
    seen = len(np.unique(selected))
    return dict(
        hits=len(selected),
        unique=seen,
        repeat=len(selected) - seen,
        repeat_share=1 - seen / len(selected) if len(selected) else None,
    )


def describe(x):
    return dict(zip(("p10", "median", "p90"), np.quantile(x, [0.1, 0.5, 0.9]).tolist()))


def selection(args, out):
    root = args.master / "release"
    windows = root / "windows.jsonl"
    proof = read(args.activity / "verified.json")
    meta = read(args.indicator / "indicator.json")
    attributes = read(args.indicator / "stream.json")
    if (
        sha256(windows) != proof["windows_sha"]
        or proof["windows_sha"] != attributes["source"]
        or sha256(root / "parents.tsv") != proof["parents_sha"]
        or sha256(args.indicator / "scores.npy") != meta["sha256"]
    ):
        raise ValueError("source mismatch")
    with np.load(args.exposure / "marks.npz", allow_pickle=False) as z:
        ids, mark = z["ids"], z["any"] > 0
    human = read(args.exposure / "human.json")["results"]["any"]
    active, known = matched_ids(ids, mark)
    if (len(known), len(ids)) != (2819, 82080):
        raise ValueError("unexpected reference cohort")
    testfile = args.external / "orcas.jsonl"
    if sha256(testfile) != read(args.external / "summary.json")["orcas"]["hash"]:
        raise ValueError("test identity")
    ext = list(rows(testfile))
    test = [i for i, r in enumerate(ext) if r["file"].split("/")[1] == "test"]
    if len(ext) != TEST or len(test) != 800:
        raise ValueError("test support")
    ext_index = np.array(test, dtype=np.int64)
    labels = np.array([ext[i]["file"].split("/")[2] != "neg" for i in test])
    if labels.sum() != 500:
        raise ValueError("label distribution")
    records = [
        (i, r)
        for i, r in enumerate(t for t in rows(windows) if t["split"] == "train")
        if r["family"] == "DORI-ONC"
    ]
    if not np.array_equal([i for i, _ in records], ids):
        raise ValueError("DORI order")
    full = np.load(args.indicator / "scores.npy", allow_pickle=False)
    if full.shape != (TEST + TRAIN, 12):
        raise ValueError("class count")
    maxima = full[TEST:].max(1)
    summary = read(args.indicator / "checked.json")["tables"]["all"]
    repeats = {}
    for name in ("A", "sample", "energy"):
        if name == "A":
            mapping = np.arange(TRAIN)
        else:
            file = args.activity / (name + ".npz")
            if sha256(file) != proof[name]:
                raise ValueError("mapping")
            with np.load(file, allow_pickle=False) as z:
                mapping = z["mapping"]
        if mapping.shape != (TRAIN,) or np.min(mapping) < 0 or np.max(mapping) >= TRAIN:
            raise ValueError("mapping shape")
        chosen = mapping[np.isin(mapping, known)]
        if len(chosen) != human[name]["hits"] or len(np.unique(chosen)) != human[name]["unique"]:
            raise ValueError("mark support mismatch")
        repeats[name] = {}
        for cut in CUTS:
            stat = count_hits(maxima, mapping, cut)
            if stat["hits"] != round(summary[name][str(cut)]["share"] * TRAIN):
                raise ValueError("reference difference")
            repeats[name][str(cut)] = stat
    ix = np.r_[ext_index, TEST + active]
    take = set(active.tolist())
    np.savez(
        out / "plan.npz", indices=ix, reference=full[ix], san=labels, marked=np.isin(active, known)
    )
    save(
        out / "plan.json",
        dict(
            checked=sha256(args.indicator / "checked.json"),
            score=meta["sha256"],
            marks=sha256(args.exposure / "marks.npz"),
            selection=sha256(args.activity / "verified.json"),
            plan=sha256(out / "plan.npz"),
            n=len(ix),
            repeats=repeats,
            classes=meta["classes"],
            model=meta["model"],
            windows=proof["windows_sha"],
            test=sha256(testfile),
        ),
    )
    return [ext[i] for i in test], [r for i, r in records if i in take]


def prepare(args, out, scratch):
    import shutil

    import soundfile as sf
    from scipy.signal import resample_poly

    if shutil.disk_usage(scratch).free < 3 << 30:
        raise OSError("insufficient local scratch")
    test, marked = selection(args, out)
    n = len(test) + len(marked)
    x = np.lib.format.open_memmap(scratch / "input.npy", mode="w+", shape=(n, SAMPLES), dtype="<f4")
    log("sample", n=n, test=len(test), dori=len(marked))
    with zipfile.ZipFile(args.clips) as arc:
        for i, record in enumerate(test):
            raw, hz = sf.read(io.BytesIO(arc.read(record["file"])), dtype="float32")
            if hz != 64000 or hashlib.sha256(raw.tobytes()).hexdigest() != record["pcm"]:
                raise ValueError("test pcm")
            x[i] = resample_poly(raw[16000:176000], 3, 8)
    with (args.master / "release/parents.tsv").open(encoding="utf8") as h:
        byid = {r["parent_id"]: r for r in csv.DictReader(h, delimiter="\t")}
    tick = time.monotonic()
    stream = None
    previous = None
    try:
        for i, row in enumerate(marked, len(test)):
            k = row["parent_id"]
            if k != previous:
                if stream is not None:
                    stream.close()
                r = byid[k]
                path = args.master / r["relative_path"]
                if (
                    path.resolve() != path
                    or args.master not in path.parents
                    or sha256(path) != r["master_sha256"]
                ):
                    raise ValueError("train checksum")
                stream = sf.SoundFile(path)
                if stream.samplerate != 32000 or stream.channels != 1:
                    raise ValueError("audio contract")
                previous = k
            position = row["start_sample_32k"] - row["block_start_sample_32k"]
            stream.seek(position)
            raw = stream.read(80000, dtype="float32")
            if len(raw) != 80000:
                raise ValueError("short source")
            x[i] = resample_poly(raw, 3, 4)
            if time.monotonic() - tick > 55:
                log("prepare", n=i, total=n, errors=0)
                tick = time.monotonic()
    finally:
        if stream is not None:
            stream.close()
    x.flush()
    log("prepared", n=n, errors=0)


def infer(out, scratch):
    from .clip_backend import Whale

    plan = read(out / "plan.json")
    if sha256(out / "plan.npz") != plan["plan"]:
        raise ValueError("changed plan")
    net = Whale()
    if (
        net.digest != plan["model"]
        or list(net.classes) != plan["classes"]
        or net.hz != 24000
        or net.width != 120000
    ):
        raise ValueError("wrong model")
    x = np.load(scratch / "input.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != (plan["n"], SAMPLES):
        raise ValueError("input shape")
    tf = net.tf

    def score(batch):
        inp = np.pad(batch, ((0, BLOCK - len(batch)), (30000, 30000)))
        raw = net.api["score"](
            waveform=tf.convert_to_tensor(inp[:, :, None]),
            context_step_samples=tf.constant(net.width, dtype=tf.int64),
        )["score"].numpy()
        if raw.shape != (BLOCK, 1, 12) or not ((raw >= 0) & (raw <= 1)).all():
            raise ValueError("scores")
        return raw[: len(batch), 0]

    with np.load(out / "plan.npz", allow_pickle=False) as h:
        original = h["reference"]
    transformed = np.empty_like(original)
    power = np.empty(len(x))
    gain = np.empty(len(x))
    error = 0.0
    tick = time.monotonic()
    for j in range(0, len(x), BLOCK):
        sl = slice(j, j + BLOCK)
        batch = x[sl]
        error = max(error, float(np.max(np.abs(score(batch) - original[sl]))))
        if error > TOLERANCE:
            raise ValueError(f"failed replay: {error}")
        y, power[sl], gain[sl] = normalize(batch)
        transformed[sl] = score(y)
        if j == 0 or time.monotonic() - tick > 55:
            log("level_replay", done=j + len(batch), total=len(x), error=error, errors=0)
            tick = time.monotonic()
    np.savez(out / "replay.npz", normalized=transformed, rms=power, gain=gain, error=error)
    log("gain_done", n=len(x), error=error, errors=0)


def summary(out):
    from sklearn.metrics import average_precision_score, roc_auc_score

    plan = read(out / "plan.json")
    if sha256(out / "plan.npz") != plan["plan"]:
        raise ValueError("plan")
    with np.load(out / "plan.npz", allow_pickle=False) as x:
        original = x["reference"]
        san = x["san"]
        marked = x["marked"]
    with np.load(out / "replay.npz", allow_pickle=False) as x:
        normalized = x["normalized"]
        power = x["rms"]
        gain = x["gain"]
        error = float(x["error"])
    if error > TOLERANCE:
        raise ValueError("replay mismatch")
    group = np.r_[2 + san.astype(int), marked.astype(int)]
    classes = plan["classes"]
    target = [classes.index(t) for t in ("Oo", "Mn")]
    stats = {}
    for i, kind in enumerate(("unlabelled", "marked", "san_other", "san_cetacean")):
        take = group == i
        info = stats[kind] = dict(
            n=int(take.sum()),
            power=describe(power[take]),
            gain=describe(gain[take]),
            capped=int((gain[take] >= 100).sum()),
            silent=int((power[take] == 0).sum()),
        )
        for tag, raw in [("original", original), ("adjusted", normalized)]:
            z = raw[take]
            v = (z if i < 2 else z[:, target]).max(1)
            info[tag] = dict(
                score=describe(v),
                mean=float(v.mean()),
                hits={str(t): int((v >= t).sum()) for t in CUTS},
            )
    for tag, raw in [("original", original), ("adjusted", normalized)]:
        v = raw[: len(san)][:, target].max(1)
        stats["san_" + tag] = dict(
            ap=float(average_precision_score(san, v)), auc=float(roc_auc_score(san, v))
        )
    save(
        out / "amplitude.json",
        dict(
            repeats=plan["repeats"],
            stats=stats,
            model=plan["model"],
            error=error,
            target_dbfs=-24,
            cap=100,
            peak=0.98,
            tolerance=TOLERANCE,
            posthoc=True,
        ),
    )
    save(
        out / "verified.json",
        dict(
            plan=sha256(out / "plan.json"),
            replay=sha256(out / "replay.npz"),
            summary=sha256(out / "amplitude.json"),
        ),
    )
    log("sensitivity_complete", errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "infer", "summary"])
    for source in ("master", "clips", "indicator", "exposure", "activity", "external"):
        p.add_argument("--" + source, type=Path)
    cfg = p.parse_args()
    output = Path(os.environ["MMB_OUT"])
    temp = Path(os.environ["TMPDIR"])
    if cfg.mode == "prepare":
        if not all(
            isinstance(v, Path) and v.is_absolute() for k, v in vars(cfg).items() if k != "mode"
        ):
            p.error("all source paths are required for preparation")
        prepare(cfg, output, temp)
    elif cfg.mode == "infer":
        infer(output, temp)
    else:
        summary(output)
