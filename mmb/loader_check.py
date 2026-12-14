"""Technical WAV export, ordinary-loader equivalence and batch ID checks."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

from .io import log, rows, save, sha256
from .window_reader import read_ssl_window


def export(manifest, dest, rate):
    items = sorted(rows(manifest), key=lambda r: r["window_id"])
    if len(items) != 100 or len(set(r["window_id"] for r in items)) != 100:
        raise ValueError("expected 100 unique smoke windows")
    (dest/"manifest").mkdir(exist_ok=True, parents=True)
    groups = {"train": set(), "validation": set()}
    for role, subset in (("train", "pretrain"), ("validation", "valid_0")):
        path = dest/"manifest"/(subset+".tsv")
        with path.open("w", encoding="utf8", newline="\n") as f, path.with_suffix(".ids").open(
                "w", encoding="utf8", newline="\n") as ids:
            f.write(str(dest.resolve())+"\n")
            for row in items:
                if row["split"] != role:
                    continue
                groups[role].add(row["group_id"])
                name = hashlib.sha256(row["window_id"].encode()).hexdigest()
                rel = Path("wav", name[:3], name+".wav")
                (dest/rel).parent.mkdir(parents=True, exist_ok=True)
                sf.write(dest/rel, read_ssl_window(row, rate), 32000, subtype="FLOAT")
                f.write(rel.as_posix()+"\t80000\n")
                ids.write(row["window_id"]+"\n")
    if not all(groups.values()) or groups["train"] & groups["validation"]:
        raise ValueError("split contamination")


def parity(root, dest, rate, config, out):
    from animal2vec.torch2_compat import apply_torch2_fairseq_compat
    apply_torch2_fairseq_compat()
    from .indexed import IdentifiedWavDataset, IndexedAudioDataset
    base = yaml.safe_load(config.read_text(encoding="utf8"))
    kw = dict(sample_rate=32000, max_sample_size=80000, min_sample_size=80000, min_label_size=-1,
              return_labels=False, pad=False, normalize=True,
              conv_feature_layers=base["task"]["conv_feature_layers"], num_buckets=0)
    results = {}
    for name in ("pretrain", "valid_0"):
        ordinary = IdentifiedWavDataset(str(dest/"manifest"/(name+".tsv")), **kw)
        indexed = IndexedAudioDataset(str(root/"manifest"/(name+".jsonl")), rate, **kw)
        if len(ordinary) != len(indexed) or not np.array_equal(ordinary.identities, indexed.identities):
            raise ValueError("different ID sets")
        batches = []
        for dataset in (ordinary, indexed):
            np.random.seed(17)
            ordered = dataset.ordered_indices()
            plan = dataset.batch_by_size(ordered, max_tokens=320000, required_batch_size_multiple=1)
            batches.append([list(map(int, seq)) for seq in plan])
        if batches[0] != batches[1] or sorted(sum(batches[0], [])) != list(range(len(indexed))):
            raise ValueError("different or incomplete batch order")
        worst = 0.
        for batch in batches[0]:
            standard = ordinary.collater([ordinary[k] for k in batch])
            actual = indexed.collater([indexed[k] for k in batch])
            for field in ("source", "window_id"):
                if standard["net_input"][field].shape != actual["net_input"][field].shape:
                    raise ValueError("collation shape")
            if not torch.equal(standard["net_input"]["window_id"], actual["net_input"]["window_id"]):
                raise ValueError("collation ID")
            x = actual["net_input"]["source"]
            if x.shape[1] != 80000 or not torch.isfinite(x).all():
                raise ValueError("invalid normalized window")
            worst = max(worst, float((standard["net_input"]["source"]-x).abs().max()))
        if worst > 1e-6 or (name == "pretrain" and len(batches[0]) < 20):
            raise ValueError("reader parity")
        results[name] = dict(count=len(indexed), batches=batches[0][:20], maximum_difference=worst,
                             ids=sha256(dest/"manifest"/(name+".ids")))
        log("collation", subset=name, band=rate, maximum=worst, batches=len(batches[0]))
    save(out/(f"parity-{rate}.json"), results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "dest", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("rate", type=int)
    args = p.parse_args()
    export(args.root/"windows.jsonl", args.dest, args.rate)
    parity(args.root, args.dest, args.rate, args.base, args.out)
