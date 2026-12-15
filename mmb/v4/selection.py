"""Predefined out-of-domain checks. No fitting a detector on evaluation recordings."""

from __future__ import annotations

import hashlib
import io
import os
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from mmb.io import log, read, rows, save, sha256

from .activity import features


def metrics(y, z):
    order = np.argsort(-z, kind="stable")
    return dict(
        ap=float(average_precision_score(y, z)),
        auc=float(roc_auc_score(y, z)),
        positive=float(y.mean()),
        n=len(y),
        top={str(t): float(y[order[: round(t * len(y))]].mean()) for t in (0.1, 0.25, 0.5)},
        quantiles=np.quantile(z, [0.1, 0.5, 0.9]).tolist(),
    )


def orcas(folder, index, out):
    check = read(index / "summary.json")["orcas"]
    assert sha256(index / "orcas.jsonl") == check["hash"] and check["duplicates"] == 0
    items = list(rows(index / "orcas.jsonl"))
    assert len(items) == 9600 and len({t["pcm"] for t in items}) == len(items)
    names = np.array([r["file"] for r in items])
    role = np.array([n.split("/")[1] for n in names])
    label = np.array([n.split("/")[2] for n in names])
    z = []
    t = time.monotonic()
    with zipfile.ZipFile(folder / "data.zip") as f:
        for start in range(0, len(names), 32):
            batch = []
            for row in items[start : start + 32]:
                x, hz = sf.read(io.BytesIO(f.read(row["file"])), dtype="float32")
                assert (
                    hz == 64000
                    and x.shape == (192000,)
                    and hashlib.sha256(x).hexdigest() == row["pcm"]
                )
                # Retain the 2.5 central seconds. Two 2x low-pass operations as on the 32 kHz release.
                batch.append(x[16000:-16000])
            z.append(features(signal.resample_poly(np.stack(batch), 1, 2, axis=1)))
            if time.monotonic() - t > 55:
                log("san_juan", count=start + len(batch), errors=0)
                t = time.monotonic()
    z = np.concatenate(z)
    # No recording IDs or stations other than San Juan are supplied. Use train for scale.
    learn = z[role == "train", :5]
    med = np.median(learn, 0)
    mad = np.maximum(1.4826 * np.median(np.abs(learn - med), 0), [1.0, 1.0, 0.5, 0.01, 1.0])
    x = np.clip((z[:, :5] - med) / mad, -4, 4)
    activity = x @ np.array([0.1, 0.1, 0.3, 0.25, 0.25])
    energy = x[:, 0].copy()
    activity[z[:, 5] > 0] = energy[z[:, 5] > 0] = -5
    np.savez(
        out / "san_juan.npz",
        names=names,
        role=role,
        label=label,
        z=z,
        energy=energy,
        activity=activity,
    )
    result = {}
    for fold in ["val", "test"]:
        use = role == fold
        hist = Counter(label[use].tolist())
        assert hist == dict(srkw=400, neg=300, hb=100)
        v = {}
        for method, score in (("rms", energy), ("activity", activity)):
            take = np.flatnonzero(use)[np.argsort(-score[use], kind="stable")[:200]]
            v[method] = dict(
                cetacean=metrics(label[use] != "neg", score[use]),
                orca=metrics(label[use] == "srkw", score[use]),
                top200=Counter(label[take].tolist()),
                silent=int(z[use, 5].sum()),
            )
        result[fold] = v
    save(out / "san_juan.json", result)
    log(
        "tested_selection",
        cases=800,
        activity_ap=result["test"]["activity"]["cetacean"]["ap"],
        rms_ap=result["test"]["rms"]["cetacean"]["ap"],
    )


def whale_input(folder):
    wave = np.load(folder / "WhaleSounds_X.npy", allow_pickle=False, mmap_mode="r").reshape(
        -1, 2500
    )
    y = np.load(folder / "WhaleSounds_y.npy", allow_pickle=False).reshape(-1).astype(int)
    fold = np.full(len(y), -1, np.int8)
    for j in range(5):
        ids = np.loadtxt(folder / f"test_indices_fold_{j}.txt", dtype=int)
        assert len(np.unique(ids)) == len(ids) and (fold[ids] == -1).all()
        fold[ids] = j
    assert (fold >= 0).all() and len(wave) == len(y) == 105163
    group = np.unique(
        np.fromiter(
            (hashlib.sha256(a.tobytes()).digest() for a in wave), dtype="V32", count=len(wave)
        ),
        return_inverse=True,
    )[1]
    assert len(y) - len(np.unique(group)) == 205
    return wave, y, fold, group


def compare_whales(name, x, y, fold, group, out):
    assert len(x) == len(y) and np.isfinite(x).all()
    result = {}
    npz = dict(y=y, fold=fold, group=group)
    for policy in ("official", "purged"):
        pred = np.full(len(y), -1, int)
        removed = []
        scores = []
        for f in range(5):
            val = fold == f
            tr = ~val
            if policy == "purged":
                tr = tr & ~np.isin(group, group[val])
                if np.intersect1d(group[tr], group[val]).size:
                    raise ValueError("leakage")
            removed.append(int((~tr & ~val).sum()))
            # Same fixed regularization and classifier on both partitions.
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.1).fit(x[tr], y[tr])
            pred[val] = model.predict(x[val])
            scores.append(float(accuracy_score(y[val], pred[val])))
            log(
                "whales_fold",
                name=name,
                policy=policy,
                fold=f,
                removed=removed[-1],
                examples=int(val.sum()),
            )
        assert (pred >= 0).all()
        npz[policy] = pred
        result[policy] = dict(
            accuracy=float(accuracy_score(y, pred)),
            macro_f1=float(f1_score(y, pred, average="macro")),
            accuracy_by_fold=scores,
            removed=removed,
        )
    np.savez_compressed(out / (name + ".npz"), **npz)
    save(out / (name + ".json"), result)


def spectral(folder, out):
    x, y, fold, group = whale_input(folder)
    # Compact temporal summaries of log power, limited to the true 125 Hz Nyquist.
    rows = []
    for i in range(0, len(x), 512):
        batch = x[i : i + 512]
        a = np.lib.stride_tricks.sliding_window_view(batch, 250, axis=1)[:, ::125]
        z = fft.rfft((a - a.mean(-1, keepdims=True)) * np.hanning(250), axis=2)[:, :, 1:]
        band = np.log(1e-16 + np.abs(z) ** 2)
        rows.append(np.concatenate([band.mean(1), band.std(1), band.max(1)], axis=1))
    compare_whales("whales_spectrum", np.vstack(rows), y, fold, group, out)


if __name__ == "__main__":
    base = Path(os.environ["MMB_Y"])
    folder = base / "datasets/marine-mammal-bench/v4_external"
    out = Path(os.environ["MMB_OUT"])
    orcas(folder / "orcas", base / "reports/marine-mammal-bench/v4_external", out)
    spectral(folder / "whalesounds", out)
    log("external_checked", errors=0, outputs={p.name: sha256(p) for p in out.glob("*.json")})
