"""Exposure to human-marked intervals. No use of them for assigning SSL slots."""

from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256, write_rows

from .balance import collisions, read_order

TAXA = (
    "orca",
    "humpback",
    "pacific white sided dolphin",
    "sea lion",
    "false killer whale",
    "sperm whale",
    "northern right whale dolphin",
    "fin whale",
)
ROOT = Path(os.environ["MMB_Y"])
OUT = Path(os.environ["MMB_OUT"])
REPORTS = ROOT / "reports/marine-mammal-bench"
BASE = ROOT / "datasets/marine-mammal-bench/ssl300-random-v2/release"
ACT = REPORTS / "v4_activity"


def maps():
    proof = read(ACT / "verified.json")
    order = read_order(REPORTS / "v3_uniform/T16000", 410400)
    sample = dict(A=np.arange(410400, dtype=np.int32))
    for k in ("sample", "energy"):
        f = ACT / (k + ".npz")
        assert sha256(f) == proof[k]
        sample[k] = np.load(f, allow_pickle=False)["mapping"]
        assert not collisions(order, sample[k]).size
    seed29 = []
    rng = np.random.default_rng(29)
    for part in np.array_split(order, [5130, 10260, 15390]):
        # Preserve the set of windows, including the partial last epoch.
        seed29.append(rng.permuted(rng.permutation(part, axis=0), axis=1))
    alt = np.vstack(seed29)
    assert all(not collisions(alt, s).size for s in sample.values())
    assert np.array_equal(np.sort(alt.ravel()), np.sort(order.ravel()))
    np.savez(OUT / "order.npz", seed17=order.astype(np.int32), seed29=alt.astype(np.int32))
    final = dict(
        order=sha256(OUT / "order.npz"),
        selection=sha256(ACT / "verified.json"),
        seed17=proof["paired"]["20000"]["order"],
        windows=proof["windows_sha"],
    )
    save(OUT / "exposure.json", final)
    log("orders", **final)
    return sample, order


def stats(z, v, g):
    m = int(g.max()) + 1
    denom = np.bincount(g, weights=v, minlength=m)
    pos = np.bincount(g, weights=v * z, minlength=m)
    return denom, pos


def interval(effect, denom):
    rng = np.random.default_rng(2027)
    vals = []
    n = len(effect)
    for _ in range(100):
        ix = rng.integers(0, n, size=(100, n))
        vals.extend(effect[ix].sum(1) / denom[ix].sum(1))
    return np.quantile(vals, [0.025, 0.975]).tolist()


def union(a, b, spans):
    cursor = a
    total = 0
    for onset, r in sorted(spans):
        start = max(onset, cursor)
        stop = min(b, r)
        if stop > start:
            total += stop - start
            cursor = stop
    return total


def human(sample, order):
    catalogue = ROOT / "datasets/marine-mammal-bench/legacy16/catalogs/DORI-ONC.jsonl"
    proof = read(REPORTS / "v4_dori/dori.json")
    assert sha256(catalogue) == proof["catalogue_hash"]
    with (BASE / "parents.tsv").open(encoding="utf8") as f:
        matched = {
            Path(r["source_uri"]).name: r
            for r in csv.DictReader(f, delimiter="\t")
            if r["family"] == "DORI-ONC"
        }
    spans = defaultdict(lambda: defaultdict(list))
    intervals = []
    types = Counter()
    untimed = Counter()
    invalid = Counter()
    for r in rows(catalogue):
        name = Path(r["path_in_source"]).name
        if name not in matched:
            continue
        p = matched[name]
        assert p["source_sha256"] == r["sha256"] and p["revision"] == r["revision"]
        for m in r["annotations"]:
            if m.get("species_label_source") != "DORI (human-generated)":
                continue
            typ = m.get("species_label_clean") or ""
            types[typ] += 1
            if typ not in TAXA:
                continue
            if not (m.get("segment_start") and m.get("segment_end")):
                untimed[typ] += 1
                continue
            onset, h = float(m["segment_start"]), float(m["segment_end"])
            if not 0 <= onset < h or h > int(p["parent_n_samples_32k"]) / 32000 + 0.01:
                invalid[typ] += 1
                continue
            spans[p["parent_id"]][typ].append((onset, h))
            spans[p["parent_id"]]["any"].append((onset, h))
            intervals.append(
                dict(
                    parent=p["parent_id"],
                    group=p["group_id"],
                    role=p["split"],
                    taxon=typ,
                    start=onset,
                    stop=h,
                    license=m["license"],
                    revision=p["revision"],
                )
            )
    receipt = write_rows(OUT / "human.jsonl", intervals)
    assert sha256(BASE / "windows.jsonl") == proof["release"]
    items = []
    k = 0
    for r in rows(BASE / "windows.jsonl"):
        if r["split"] != "train":
            continue
        if r["family"] == "DORI-ONC":
            items.append((k, r["parent_id"], r["group_id"], r["start_sample_32k"] / 32000))
        k += 1
    assert k == 410400 and len(items) == 82080
    ids = np.array([r[0] for r in items])
    group = np.unique([r[2] for r in items], return_inverse=True)[1]
    result = dict(
        groups=len(np.unique(group)),
        untimed=untimed,
        invalid=invalid,
        families=types,
        intervals=receipt,
        total_intervals=len(intervals),
        results={},
    )
    data = {}
    for key in ("any",) + TAXA:
        if key != "any" and types[key] == 0:
            continue
        z = np.array([union(a, a + 2.5, spans[p][key]) for _, p, _, a in items]) / 2.5
        if not z.any():
            continue
        data[key] = z
        obs = {}
        for method, mapping in sample.items():
            times = np.bincount(mapping, minlength=k)[ids]
            actual = np.bincount(mapping[order.ravel()], minlength=k)[ids]
            ix = z > 0
            den, count = stats(z, times, group)
            ref, base = stats(z, np.ones(len(z)), group)
            assert np.array_equal(ref, den)
            obs[method] = dict(
                windows=len(times),
                hits=int(times[ix].sum()),
                unique=int((times[ix] > 0).sum()),
                unique_parents=len(
                    {p for i, (_, p, _, _) in enumerate(items) if ix[i] and times[i]}
                ),
                marked_seconds=float(count.sum() * 2.5),
                fraction=float(count.sum() / den.sum()),
                difference=float((count - base).sum() / den.sum()),
                ci=interval(count - base, den),
                seen_seconds_20k=float((actual * z).sum() * 2.5),
                fraction_20k=float((actual * z).sum() / actual.sum()),
            )
        result["results"][key] = obs
    np.savez_compressed(OUT / "marks.npz", ids=ids, groups=group, **data)
    save(OUT / "human.json", result)
    log("observed", taxa=list(data), groups=result["groups"], human=receipt, errors=0)


if __name__ == "__main__":
    human(*maps())
