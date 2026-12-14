"""Freeze an independently verified release and construct blind listening packets."""
from __future__ import annotations

import argparse
import csv
import heapq
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from .calendar_check import audit
from .collection import plan, stem
from .eligibility import reviewed_spectra
from .owner import owner
from .io import canonical, key, log, read, reserve, rows, save, sha256, write_rows
from .window_reader import read_ssl_window

RELEASE = "ssl300-random-v2"
ROLES = {"train": 410400, "validation": 21600}
PROTECTED = dict(species=1579, species_exclusions=118, clicks=120, W_archive=38,
                 hiceas=677)
COLUMNS = ("parent_id", "group_id", "family", "stratum", "split", "source_uri", "revision",
           "source_sha256", "channel", "master_path", "master_hz", "eligible_max_hz",
           "parent_n_samples_32k", "block_start_sample_32k")


def check_overlap(folder, records, manifests):
    receipt = read(folder/"audit.json")
    if (not receipt["ssl_only"] or receipt["review_required"] or receipt["matches"]
            or receipt["controls"] != dict(original=192, renamed=192, cut=192, reencoded=192, unrelated=0)
            or sha256(folder/"controls.json") != receipt["control_sha"]
            or sha256(folder/"candidates.jsonl") != receipt["pairs"]):
        raise ValueError("fingerprint hold or missing positive and negative controls")
    protected, seen = Counter(), set()
    for directory, digest in receipt["sources"].items():
        p = Path(directory)
        if sha256(p/"proof.json") != digest or sha256(p/"index.jsonl") != read(p/"proof.json")["index"]:
            raise ValueError("fingerprint inventory changed")
        for row in rows(p/"index.jsonl"):
            if row["collection"] != "ssl":
                protected[row["collection"]] += 1
                continue
            ident = row["id"]
            r = records[ident]
            manifest = "provisional/" + stem(r) + "/" + r["split"] + ".jsonl"
            if (ident in seen or r["source_sha256"] != row["source_sha"]
                    or r["master_sha256"] != row["file_sha"] or r["master_pcm_sha256"] != row["pcm"]
                    or r["source_pcm_sha256"] != row["source_pcm"] or manifests[manifest] != row["receipt"]):
                raise ValueError("fingerprint mismatch " + ident)
            seen.add(ident)
    expected = dict(PROTECTED,field=owner()["files"],clips=owner()["clips"])
    if protected != expected or seen != set(records) or receipt["files"] != sum(protected.values())+len(seen):
        raise ValueError("incomplete protection")
    return dict(sha256=sha256(folder/"audit.json"), protected=protected,
                landmarks=receipt["landmarks"], candidates=receipt["candidates"])


def check_files(records, workers):
    def verify(r):
        path = Path(r["master_path"])
        if path.is_symlink() or path.stat().st_size != r["master_bytes"] or sha256(path) != r["master_sha256"]:
            raise ValueError("master changed " + r["parent_id"])

    last = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(verify, records.values())):
            if time.monotonic()-last > 55:
                log("checksums", checked=i+1, total=len(records))
                last = time.monotonic()


def table(path, records):
    names = sorted(set().union(*(set(r) for r in records.values()))-{"starts"})
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for p in sorted(records):
            r = records[p]
            # Optional provenance such as revision_dir exists only for replacement
            # parents. Require every input needed for reading before serializing.
            missing = (set(COLUMNS) | {"master_sha256", "master_bytes", "relative_path"}) - r.keys()
            if missing:
                raise ValueError(f"missing parent fields: {sorted(missing)}")
            w.writerow({k: canonical(v) if isinstance(v, (list, dict)) else v
                        for k,v in r.items() if k != "starts"})
    return sha256(path)


class Windows:
    def __init__(self, records):
        self.records = records
        self.counts = Counter()
        self.support = Counter()
        self.audit = defaultdict(list)

    def __iter__(self):
        ids = set()
        for p in sorted(self.records):
            r = self.records[p]
            meta = {k: r[k] for k in COLUMNS}
            role = r["split"]
            family = r["family"]
            self.counts[role] += len(r["starts"])
            self.support[family, role, r["source_valid_bits"]] += len(r["starts"])
            for start in sorted(r["starts"]):
                uid = key(RELEASE, p, r["channel"], start)
                short = int(uid[:15], 16)
                if short in ids:
                    raise ValueError("duplicate window or short ID collision")
                ids.add(short)
                window = dict(meta, window_id=uid, start_sample_32k=start, n_samples_32k=80000)
                if role == "train":
                    score = int(key("MMB21", "audit", uid), 16)
                    pool = self.audit[family]
                    entry = (-score, uid, window)
                    if len(pool) < 50:
                        heapq.heappush(pool, entry)
                    elif entry > pool[0]:
                        heapq.heapreplace(pool, entry)
                yield window


def packet(pool, out):
    chosen = [row for items in pool.values() for _, _, row in items]
    if len(chosen) != 250 or len(pool) != 5:
        raise ValueError("incomplete listening sample")
    blind = out/"blind"
    blind.mkdir()
    mapping = []
    for r in sorted(chosen, key=lambda v: key("MMB21", "blind", v["window_id"])):
        alias = key("blind", r["window_id"])[:18]
        path = blind/(alias+".wav")
        audio = read_ssl_window(r, 32000)
        sf.write(path, audio, 32000, subtype="PCM_24")
        mapping.append(dict(id=alias, sha256=sha256(path), **r))
    labels = ["impulses", "tonal_calls", "vessel", "other_background", "uncertain"]
    write_rows(blind/"template.jsonl", (dict(id=r["id"], **dict.fromkeys(labels)) for r in mapping))
    return write_rows(out/"listener_key.jsonl", mapping)


def freeze(opt):
    specs = plan(opt.plan)
    report, records, groups, issues = audit(specs, opt.root)
    if issues or not report["accepted"] or report["total"] != sum(ROLES.values()):
        raise ValueError("unresolved calendar or acquisition")
    overlap = check_overlap(opt.overlap, records, report["hashes"])
    decisions, spectra = reviewed_spectra(opt.spectra, records)
    for p, r in records.items():
        r.update(decisions[p])
        if r["eligible_max_hz"] != 32000:
            raise ValueError("insufficient evidence " + p)
        r.update(group_id=groups[p], relative_path=Path(r["master_path"]).relative_to(opt.root).as_posix())
    reserve(opt.root, 2**30)
    out = opt.root/"release"
    if out.exists():
        raise FileExistsError(out)
    stage = opt.root/("release.building-"+opt.out.name)
    stage.mkdir()
    parents_hash = table(stage/"parents.tsv", records)
    check_files(records, opt.workers)
    shutil.copyfile(opt.plan, stage/"plan.tsv")
    save(stage/"calendar.json", report)
    windows = Windows(records)
    index = write_rows(stage/"windows.jsonl", windows)
    if windows.counts != ROLES:
        raise ValueError("final role counts")
    listener = packet(windows.audit, stage)
    support = [dict(family=f, split=s, source_bits=b, windows=n, hours=n/1440)
               for (f, s, b), n in sorted(windows.support.items())]
    proof = dict(release=RELEASE, roles=windows.counts, parents=len(records), groups=report["groups"],
                 calendar_sha=sha256(stage/"calendar.json"), plan_sha=sha256(stage/"plan.tsv"),
                 parents_sha=parents_hash, windows_sha=index,
                 listener_key_sha=listener, listening="independent readers required",
                 support=support, overlap=overlap, spectra=spectra,
                 master_bytes=sum(r["master_bytes"] for r in records.values()))
    save(stage/"acceptance.json", proof)
    stage.rename(out)
    save(opt.out/"accepted.json", proof)
    log("frozen", parents=len(records), windows=windows.counts, index=index, acceptance=sha256(out/"acceptance.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("overlap", type=Path)
    parser.add_argument("spectra", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    freeze(parser.parse_args())
