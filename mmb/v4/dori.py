"""Independent presence-only verification plus metadata feasibility of the 16-kHz scale control."""

import csv
import hashlib
import io
import os
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from mmb.io import log, read, rows, save, sha256, write_rows

ROOT = Path(os.environ["MMB_Y"])
LEGACY = ROOT / "datasets/marine-mammal-bench/legacy16"
BASE = ROOT / "datasets/marine-mammal-bench/ssl300-random-v2/release"
SCORES = ROOT / "reports/marine-mammal-bench/v4_activity"
OUT = Path(os.environ["MMB_OUT"])


def audit():
    used = defaultdict(list)
    valid = defaultdict(list)
    names = {}
    check = read(BASE / "acceptance.json")
    for f in ("parents", "windows"):
        assert sha256(BASE / (f + (".tsv" if f == "parents" else ".jsonl"))) == check[f + "_sha"]
    with (BASE / "parents.tsv").open(encoding="utf8") as h:
        parents = {r["parent_id"]: r for r in csv.DictReader(h, delimiter="\t")}
    release_hashes = {r["source_sha256"] for r in parents.values()}
    release_names = {Path(r["source_uri"].split("?")[0]).name for r in parents.values()}
    ids = []
    for r in rows(BASE / "windows.jsonl"):
        train = r["split"] == "train"
        idx = len(ids)
        if train:
            ids.append(int(r["window_id"][:15], 16))
        if r["family"] != "DORI-ONC":
            continue
        filename = Path(r["source_uri"]).name
        names[filename] = r["parent_id"]
        a = r["start_sample_32k"] / 32000
        (used if train else valid)[filename].append((a, a + 2.5, idx if train else -1))
    info = read(SCORES / "verified.json")
    arrays = {}
    for key in ["sample", "energy"]:
        path = SCORES / (key + ".npz")
        assert sha256(path) == info[key]
        z = dict(np.load(path, allow_pickle=False))
        assert np.array_equal(z["identities"], ids)
        arrays[key] = z["mapping"]
    catalog = LEGACY / "catalogs/DORI-ONC.jsonl"
    allmeta = {}
    origin = Counter()
    label = Counter()
    positive = defaultdict(list)
    for record in rows(catalog):
        name = Path(record["path_in_source"]).name
        if name in names:
            p = parents[names[name]]
            if p["revision"] != record["revision"] or record["sha256"] != p["source_sha256"]:
                raise ValueError("catalogue and release have different content")
            allmeta[name] = record
        for m in record.get("annotations") or []:
            src = m.get("species_label_source", "")
            typ = m.get("species_label_clean", "")
            origin[(src, typ)] += 1
            if name in names:
                label[(src, typ, m.get("call_annotation_clean", ""))] += 1
            if src == "DORI (human-generated)" and typ == "orca":
                try:
                    a, b = float(m["segment_start"]), float(m["segment_end"])
                except (ValueError, KeyError):
                    continue
                if b > a >= 0:
                    positive[name].append((a, b))

    def hist(d):
        return [[list(k), v] for k, v in d.most_common(20)]

    result = dict(
        catalogue_hash=sha256(catalog),
        release=check["windows_sha"],
        total=len(names),
        matched=len(allmeta),
        sources=hist(origin),
        release_labels=hist(label),
        positives_files=len(positive),
        intervals=sum(map(len, positive.values())),
    )
    presence = np.zeros(len(ids), np.int8)
    covered = np.zeros(len(ids), bool)
    evidence = []
    for fname, windows in used.items():
        d = parents[names[fname]]
        for a, b, i in windows:
            covered[i] = True
            hit = any(a < r and b > onset for onset, r in positive.get(fname, []))
            if hit:
                presence[i] = 1
                evidence.append(
                    dict(slot=i, parent=d["parent_id"], group=d["group_id"], start=a, stop=b)
                )
    result["dori_windows"] = int(covered.sum())
    result["observed_parents"] = len({r["parent"] for r in evidence})
    result["observed_groups"] = len({r["group"] for r in evidence})
    result["evidence"] = write_rows(OUT / "observed.jsonl", evidence)
    result["train"] = {}
    for k, a in dict(A=np.arange(len(ids)), **arrays).items():
        ix = a[covered]
        assert covered[ix].all()
        hit = ix[presence[ix] > 0]
        result["train"][k] = dict(
            hits=len(hit),
            unique=len(set(hit.tolist())),
            total=len(ix),
            fraction=float(presence[ix].mean()),
        )
    result["validation"] = sum(
        any(a < r and b > onset for onset, r in positive.get(name, []))
        for name, windows in valid.items()
        for a, b, _ in windows
    )
    save(OUT / "dori.json", result)
    log(
        "dori_overlap",
        matches=len(allmeta),
        groups=result["observed_groups"],
        train=result["train"],
    )
    status = read(LEGACY / "index/split.json")
    manifest = LEGACY / "prepared/prepared_manifest.jsonl"
    assert sha256(manifest) == status["prepared_manifest_sha256"]
    totals = defaultdict(Counter)
    probe = defaultdict(list)
    bydate = defaultdict(Counter)
    for j, r in enumerate(rows(manifest)):
        source = r["source"]
        k = r["source_key"]
        group = source.get("session_id") or source.get("deployment_id") or source["source_id"]
        name = Path(source.get("path_in_source") or "").name
        same = source.get("sha256") in release_hashes or name in release_names
        sec = r["segment_count"] * 5
        t = totals[k]
        t["shards"] += 1
        t["seconds"] += sec
        t["overlap_candidates"] += int(same)
        t["overlap_seconds"] += sec * int(same)
        if not same:
            bydate[k][group] += sec
            if len(probe[k]) < 3:
                path = Path(r["tar_path"])
                detail = dict(
                    available=path.is_file(),
                    source=source["source_id"],
                    group=group,
                    keys=sorted(source.keys()),
                    seconds=sec,
                )
                if path.is_file() and Path(r["receipt_path"]).is_file():
                    meta = read(Path(r["receipt_path"]))
                    detail.update(
                        native=meta["native"],
                        ready=meta["ready_for_training"],
                        decoded=meta["full_decode_verified"],
                        n=meta["segment_count"],
                    )
                    with tarfile.open(path) as z:
                        seg = meta["segments"][0]
                        with sf.SoundFile(io.BytesIO(z.extractfile(seg["member"]).read())) as f:
                            x = f.read(dtype="int16")
                            detail.update(
                                hz=f.samplerate,
                                channels=f.channels,
                                len=len(x),
                                hash=hashlib.sha256(x.tobytes()).hexdigest() == seg["pcm_sha256"],
                            )
                probe[k].append(detail)
    save(
        OUT / "scale.json",
        dict(
            totals=totals,
            probes=probe,
            groups={k: len(t) for k, t in bydate.items()},
            bounded_hours={
                k: sum(min(v, 18000) for v in t.values()) / 3600 for k, t in bydate.items()
            },
        ),
    )
    log("capacity_done", shards=sum(t["shards"] for t in totals.values()), errors=0)


if __name__ == "__main__":
    audit()
