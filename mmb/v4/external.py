"""Inventory independent data as streams. Do not extract archive paths."""

import csv
import hashlib
import io
import os
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from mmb.io import log, read, save, sha256, write_rows


def whales(root):
    x = np.load(root / "WhaleSounds_X.npy", allow_pickle=False, mmap_mode="r")
    yy = root / "WhaleSounds_y.npy"
    if yy.exists():
        y = np.load(yy, allow_pickle=False).reshape(-1)
    else:
        y = np.loadtxt(root / "WhaleSounds_labels.csv", skiprows=1)
    assert len(x) == len(y) == 105163 and x.size == len(y) * 2500
    fold = np.full(len(y), -1, np.int8)
    indices = [np.loadtxt(root / f"test_indices_fold_{j}.txt", dtype=int) for j in range(5)]
    start = np.concatenate(indices).min()
    assert start in (0, 1)
    for j, ids in enumerate(indices):
        assert len(set(ids)) == len(ids) and (fold[ids - start] == -1).all()
        fold[ids - start] = j
    assert (fold >= 0).all()
    x = x.reshape(len(y), 2500)
    groups = {}
    with open(root / "WhaleSounds_labels.csv", encoding="utf8") as f:
        labels = np.array([row["label"] for row in csv.DictReader(f)])
    for i, a in enumerate(x):
        if not np.isfinite(a).all():
            raise ValueError("nonfinite")
        groups.setdefault(hashlib.sha256(a.tobytes()).hexdigest(), set()).add(int(fold[i]))
    return dict(
        hz=250,
        shape=x.shape,
        classes=Counter(y.astype(str).tolist()),
        identifiers=Counter(labels.tolist()),
        agreement=bool((labels == y.astype(str)).all()),
        duplicates=len(x) - len(groups),
        cross_fold_copies=sum(len(g) > 1 for g in groups.values()),
        zero_index_shift=int(start),
        folds=np.bincount(fold).tolist(),
        hours=len(x) / 360.0,
    )


def inventory(z, label, meta, out):
    import time

    shapes = Counter()
    names = []
    extra = []
    seen = set()
    stamp = time.monotonic()

    def verify():
        nonlocal stamp
        for n in z.infolist():
            q = n.filename
            if n.is_dir() or q.startswith("__MACOSX") or Path(q).name.startswith("._"):
                continue
            if not q.lower().endswith((".wav", ".aiff", ".flac")):
                extra.append(q)
                continue
            if n.file_size > 2**29:
                raise ValueError("oversized entry")
            b = z.read(n)
            with sf.SoundFile(io.BytesIO(b)) as f:
                v = f.read(dtype="float32")
                if not np.isfinite(v).all() or not len(v):
                    raise ValueError("nonfinite or empty")
                shapes[str((f.samplerate, len(f), f.channels, f.subtype))] += 1
                names.append(q)
                h = hashlib.sha256(v).hexdigest()
                seen.add(h)
                yield dict(file=q, rate=f.samplerate, n=len(f), channels=f.channels, pcm=h)
                if time.monotonic() - stamp > 55:
                    log("external_files", dataset=label, count=len(names), errors=0)
                    stamp = time.monotonic()

    digest = write_rows(out / (label + ".jsonl"), verify())
    meta[label] = dict(
        count=len(names),
        duplicates=len(names) - len(seen),
        hash=digest,
        shapes=shapes.most_common(10),
        names=names[:: max(1, len(names) // 20)][:20],
        extra=extra[:18],
        folders=Counter([str(Path(n).parent) for n in names]).most_common(10),
    )


def main():
    base = Path(os.environ["MMB_Y"])
    out = Path(os.environ["MMB_OUT"])
    root = base / "datasets/marine-mammal-bench/v4_external"
    checks = read(base / "reports/marine-mammal-bench/v4_catalog/receipts.json")
    log("external_start", records=len(checks))
    for row in checks:
        if row["key"] in ("bremer", "orcas", "whalesounds"):
            assert row["ok"] and sha256(root / row["key"] / row["file"]) == row["digest"]
    meta = {}
    meta["whalesounds"] = whales(root / "whalesounds")
    save(out / "summary.json", meta)
    with zipfile.ZipFile(next((root / "bremer").glob("*.zip"))) as z:
        file = next(p for p in z.namelist() if p.endswith(".zip"))
        with zipfile.ZipFile(io.BytesIO(z.read(file))) as nested:
            inventory(nested, "bremer", meta, out)
    save(out / "summary.json", meta)
    with zipfile.ZipFile(root / "orcas/data.zip") as z:
        inventory(z, "orcas", meta, out)
    save(out / "summary.json", meta)
    log("external_complete", counts={k: x.get("count", 105163) for k, x in meta.items()}, errors=0)


if __name__ == "__main__":
    main()
