"""Stream to a frozen, independent whale indicator. No score is used for sampling."""

from __future__ import annotations

import csv
import io
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256

ROOT = Path(os.environ["MMB_Y"])
DATA = ROOT / "datasets/marine-mammal-bench"
REP = ROOT / "reports/marine-mammal-bench"
OUT = Path(os.environ["MMB_OUT"])
MAIN = 410400
CHECK = 9600
N = MAIN + CHECK


def batches():
    import soundfile as sf
    from scipy.signal import resample_poly

    z = DATA / "v4_external/orcas/data.zip"
    path = REP / "v4_external/orcas.jsonl"
    assert sha256(path) == read(path.with_name("summary.json"))["orcas"]["hash"]
    # Same 2.5 central seconds used for San Juan activity measures.
    with zipfile.ZipFile(z) as f:
        pending = []
        for j, rec in enumerate(rows(path)):
            x, hz = sf.read(io.BytesIO(f.read(rec["file"])), dtype="float32")
            assert hz == 64000 and sha256_bytes(x) == rec["pcm"]
            pending.append(x[16000:176000])
            if len(pending) == 32:
                yield resample_poly(np.stack(pending), 3, 8, axis=1)
                pending.clear()
        assert j + 1 == CHECK and not pending
    base = DATA / "ssl300-random-v2"
    release = base / "release"
    proof = read(REP / "v4_activity/verified.json")
    assert sha256(release / "windows.jsonl") == proof["windows_sha"]
    assert sha256(release / "parents.tsv") == proof["parents_sha"]
    with (release / "parents.tsv").open(encoding="utf8") as h:
        byid = {r["parent_id"]: r for r in csv.DictReader(h, delimiter="\t")}
    previous = None
    stream = None
    closed = set()
    count = 0
    totals = defaultdict(int)
    try:
        for r in rows(release / "windows.jsonl"):
            if r["split"] != "train":
                continue
            k = r["parent_id"]
            if k != previous:
                if stream is not None:
                    stream.close()
                    closed.add(previous)
                assert k not in closed
                p = byid[k]
                f = base / p["relative_path"]
                assert f.resolve() == f and base in f.parents and sha256(f) == p["master_sha256"]
                stream = sf.SoundFile(f)
                assert stream.samplerate == 32000 and stream.channels == 1
                previous = k
            pos = r["start_sample_32k"] - r["block_start_sample_32k"]
            if stream.tell() != pos:
                stream.seek(pos)
            x = stream.read(80000, dtype="float32")
            assert x.shape == (80000,)
            pending.append(x)
            totals[r["family"]] += 1
            count += 1
            if len(pending) == 32:
                yield resample_poly(np.stack(pending), 3, 4, axis=1)
                pending.clear()
    finally:
        if stream is not None:
            stream.close()
    assert count == MAIN and not pending
    save(
        OUT / "stream.json",
        dict(total=count, labels=CHECK, source=proof["windows_sha"], families=totals),
    )


def sha256_bytes(x):
    import hashlib

    return hashlib.sha256(x.tobytes()).hexdigest()


def emit():
    for batch in batches():
        assert batch.shape == (32, 60000) and np.isfinite(batch).all()
        sys.stdout.buffer.write(batch.astype("<f4", copy=False).tobytes())
    sys.stdout.buffer.flush()


def consume():
    from .clip_backend import Whale

    net = Whale()
    assert net.width == 120000 and net.hz == 24000
    log("indicator_start", n=N, labels=CHECK, width=net.width, classes=net.classes, threads=1)
    y = np.lib.format.open_memmap(OUT / "scores.npy", mode="w+", dtype="<f4", shape=(N, 12))
    t = tick = time.monotonic()
    for j in range(0, N, 32):
        b = sys.stdin.buffer.read(32 * 60000 * 4)
        x = np.frombuffer(b, dtype="<f4").reshape(32, 60000)
        a = np.pad(x, ((0, 0), (30000, 30000)))
        tf = net.tf
        pred = net.api["score"](
            waveform=tf.convert_to_tensor(a[:, :, None]),
            context_step_samples=tf.constant(net.width, dtype=tf.int64),
        )["score"].numpy()
        assert pred.shape == (32, 1, 12) and (pred >= 0).all() and (pred <= 1).all()
        y[j : j + 32] = pred[:, 0]
        if j == 0 or j + 32 == CHECK or time.monotonic() - tick > 55:
            y.flush()
            tick = time.monotonic()
            log("indicator", n=j + 32, total=N, seconds=tick - t, errors=0)
            save(OUT / "cursor.json", dict(n=j + 32, classes=net.classes))
    assert not sys.stdin.buffer.read(1)
    y.flush()
    save(
        OUT / "indicator.json",
        dict(n=N, classes=net.classes, sha256=sha256(OUT / "scores.npy"), model=net.digest),
    )
    log("indicator_done", n=N, seconds=time.monotonic() - t, errors=0)


def summarize():
    from sklearn.metrics import average_precision_score, roc_auc_score

    from .exposure import interval, stats

    info = read(OUT / "indicator.json")
    assert sha256(OUT / "scores.npy") == info["sha256"]
    z = np.load(OUT / "scores.npy", allow_pickle=False)
    names = info["classes"]
    orca, humpback = [names.index(x) for x in ("Oo", "Mn")]
    records = list(rows(REP / "v4_external/orcas.jsonl"))
    label = np.array([t["file"].split("/")[2] for t in records])
    role = np.array([t["file"].split("/")[1] for t in records])
    report = {}
    for split in ("val", "test"):
        keep = role == split
        y = label[keep] != "neg"
        score = z[:CHECK][keep][:, [orca, humpback]].max(1)
        report[split] = dict(
            ap=float(average_precision_score(y, score)),
            auc=float(roc_auc_score(y, score)),
            top25=float(y[np.argsort(-score, kind="stable")[:200]].mean()),
        )
    log("indicator_external", results=report)
    s = z[CHECK:]
    release = DATA / "ssl300-random-v2/release/windows.jsonl"
    assert sha256(release) == read(OUT / "stream.json")["source"]
    groups = []
    fam = []
    for r in rows(release):
        if r["split"] == "train":
            groups.append(r["group_id"])
            fam.append(r["family"])
    fam = np.array(fam)
    groups = np.array(groups)
    assert len(fam) == len(s) == MAIN
    selections = dict(A=np.arange(MAIN))
    for key in ("sample", "energy"):
        path = REP / "v4_activity" / (key + ".npz")
        assert sha256(path) == read(path.with_name("verified.json"))[key]
        selections[key] = np.load(path, allow_pickle=False)["mapping"]
    tables = {}
    for name in sorted(set(fam)) + ["all"]:
        ix = np.flatnonzero(fam == name) if name != "all" else np.arange(MAIN)
        _, group = np.unique(groups[ix], return_inverse=True)
        table = {}
        ref = s[ix].max(1)
        for key, sel in selections.items():
            v = s[sel[ix]]
            top = v.max(1)
            row = dict(
                n=len(top),
                mean=float(top.mean()),
                q90=float(np.quantile(top, 0.90)),
                by_class=dict(zip(names, v.mean(0, dtype=np.float64).tolist())),
            )
            for p in (0.1, 0.5, 0.9):
                diff = (top >= p).astype(int) - (ref >= p).astype(int)
                denom, count = stats(diff, np.ones(len(ix)), group)
                row[str(p)] = dict(
                    share=float((top >= p).mean()),
                    delta=float(diff.mean()),
                    ci=interval(count, denom),
                )
            table[key] = row
        tables[name] = table
    save(OUT / "checked.json", dict(external=report, tables=tables, model=info["model"]))
    log("indicator_checked", errors=0, all={k: v["0.5"] for k, v in tables["all"].items()})


if __name__ == "__main__":
    {"emit": emit, "consume": consume, "summary": summarize}[sys.argv[1]]()
