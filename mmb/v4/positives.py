"""Local training-only index of human-marked DORI intervals and independent site-shift checks."""

import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from mmb.io import log, read, rows, save, sha256


def manifest(source, report, out):
    roles = source / "release"
    accept = read(roles / "acceptance.json")
    if (
        sha256(roles / "parents.tsv") != accept["parents_sha"]
        or sha256(roles / "windows.jsonl") != accept["windows_sha"]
    ):
        raise ValueError("input contract")
    items = report / "v4_exposure"
    audit = read(items / "human.json")
    if sha256(items / "human.jsonl") != audit["intervals"]:
        raise ValueError("different annotations")
    with (roles / "parents.tsv").open(encoding="utf8") as f:
        parents = {
            r["parent_id"]: r for r in csv.DictReader(f, delimiter="\t") if r["split"] == "train"
        }
    positive = defaultdict(list)
    intervals = []
    for r in rows(items / "human.jsonl"):
        if r["role"] != "train":
            continue
        m = parents[r["parent"]]
        if m["family"] != "DORI-ONC" or m["revision"] != r["revision"]:
            raise ValueError("input identity")
        left = max(0, round(r["start"] * 32000) - int(m["block_start_sample_32k"]))
        right = min(round(r["stop"] * 32000), int(m["block_stop_sample_32k"])) - int(
            m["block_start_sample_32k"]
        )
        if right <= left:
            continue
        item = dict(
            r,
            uri=m["source_uri"].split("?")[0],
            source_sha=m["source_sha256"],
            master=m["relative_path"],
            master_sha=m["master_sha256"],
            rate=32000,
            begin=left,
            end=right,
        )
        intervals.append(item)
        positive[r["parent"]].append(item)
    examples = []
    for r in rows(roles / "windows.jsonl"):
        k = r["parent_id"]
        if k not in positive:
            continue
        if r["split"] != "train":
            raise ValueError("held-out parent")
        a = r["start_sample_32k"] - r["block_start_sample_32k"]
        hits = sorted(
            {z["taxon"] for z in positive[k] if z["begin"] <= a and z["end"] >= a + 80000}
        )
        if hits:
            p = parents[k]
            examples.append(
                dict(
                    parent=k,
                    window=r["window_id"],
                    group=r["group_id"],
                    master=p["relative_path"],
                    master_sha=p["master_sha256"],
                    rate=32000,
                    begin=a,
                    end=a + 80000,
                    taxa="|".join(hits),
                    license=positive[k][0]["license"],
                    revision=p["revision"],
                )
            )
    if not intervals or not examples or len({x["window"] for x in examples}) != len(examples):
        raise ValueError("empty or ambiguous index")
    hashes = {}
    for file, data in [("dori_intervals", intervals), ("dori_train_2p5", examples)]:
        p = out / (file + ".csv")
        with p.open("w", encoding="utf-8-sig", newline="") as h:
            writer = csv.DictWriter(h, list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        hashes[file] = sha256(p)
    return dict(
        hashes=hashes,
        records=len(intervals),
        windows=len(examples),
        seconds=len(examples) * 2.5,
        groups=len({e["group"] for e in examples}),
        by_label=Counter(e["taxa"] for e in examples),
        base=str(source),
        reference=sha256(items / "human.json"),
        role="train",
        caution="Contained in a human-marked interval. Not evidence of continuous animal sound.",
    )


def shift(report):
    p = report / "v4_selection/san_juan.npz"
    with np.load(p, allow_pickle=False) as data:
        x, classes, roles = data["z"], data["label"], data["role"]
        scores = dict(rms=data["energy"], activity=data["activity"])
    if len(roles) != 9600:
        raise ValueError("incomplete external check")
    results = []
    for role in ("train", "val", "test"):
        for label in ("neg", "srkw", "hb"):
            ix = (roles == role) & (classes == label)
            results.append(
                dict(
                    role=role,
                    group=label,
                    n=int(ix.sum()),
                    db=np.percentile(x[ix, 0], [10, 50, 90]).tolist(),
                    q50=np.median(x[ix, :5], 0).tolist(),
                    clipped_activity=int(np.sum(np.abs(scores["activity"][ix]) >= 4)),
                    zero=int(x[ix, 5].sum()),
                )
            )
    ranking = []
    for role in ("val", "test"):
        for name, val in scores.items():
            for cls in ("srkw", "hb", "either"):
                mask = (roles == role) & (
                    (classes == "neg") | (classes == cls) if cls != "either" else True
                )
                y = classes[mask] != "neg"
                ranking.append(
                    dict(
                        role=role,
                        model=name,
                        target=cls,
                        n=int(mask.sum()),
                        base=float(y.mean()),
                        ap=float(average_precision_score(y, val[mask])),
                        auc=float(roc_auc_score(y, val[mask])),
                    )
                )
    return dict(file=sha256(p), distribution=results, diagnostic=ranking)


def main():
    root = Path(os.environ["MMB_Y"])
    report = root / "reports/marine-mammal-bench"
    dest = Path(os.environ["MMB_OUT"])
    catalogue = manifest(root / "datasets/marine-mammal-bench/ssl300-random-v2", report, dest)
    save(dest / "dori.json", catalogue)
    save(dest / "san_shift.json", shift(report))
    log("catalogue", labels=len(catalogue["by_label"]), windows=catalogue["windows"], errors=0)


if __name__ == "__main__":
    main()
