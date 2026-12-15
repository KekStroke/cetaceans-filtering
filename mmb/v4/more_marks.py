"""Build a human-positive index for selected training clips, without copying audio."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mmb.io import log, read, rows, save, sha256

from .scale_source import REV, paths, previous, validate_path

TAXA = {
    "orca",
    "humpback",
    "pacific white sided dolphin",
    "sea lion",
    "false killer whale",
    "sperm whale",
    "northern right whale dolphin",
    "fin whale",
}
RATE = 16000
WIDTH = 40000


def labels(items):
    boxes = set()
    rejects = Counter()
    for item in items:
        if item.get("species_label_source") != "DORI (human-generated)":
            rejects["automatic_or_unknown"] += 1
            continue
        name = item.get("species_label_clean")
        if name not in TAXA:
            rejects["other_label"] += 1
            continue
        if item.get("license") != "CC BY 4.0":
            raise ValueError("annotation license")
        try:
            start, end = float(item["segment_start"]), float(item["segment_end"])
        except (KeyError, TypeError, ValueError):
            rejects["untimed"] += 1
            continue
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            rejects["invalid"] += 1
            continue
        boxes.add((round(start * RATE), round(end * RATE), name))
    return sorted(boxes), rejects


def hits(boxes, start):
    return sorted({name for left, right, name in boxes if left <= start and start + WIDTH <= right})


def span_days(first, last):
    before = dt.datetime.fromisoformat(first.replace("Z", "+00:00"))
    stop = before + dt.timedelta(seconds=last - 1.0e-6)
    return {
        (before + dt.timedelta(days=i)).date()
        for i in range((stop.date() - before.date()).days + 1)
    }


def run(release, checksum, audit, previous_index, out):
    old, base = paths()
    root = old / "catalogs" / "DORI-ONC.jsonl"
    proof = read(audit / "dori.json")
    if sha256(root) != proof["catalogue_hash"]:
        raise ValueError("catalogue version")
    check = release / "checked.json"
    rec = read(check)
    path = release / "selected.jsonl"
    if (
        sha256(check) != checksum
        or sha256(path) != rec["parents"]
        or sha256(base / "windows.jsonl") != proof["release"]
    ):
        raise ValueError("different release")
    selected = {r["source_id"]: r for r in rows(path)}
    if len(selected) != rec["files"]:
        raise ValueError("nonunique sources")
    old_sources = previous(base)
    old_days = set()
    for p in old_sources:
        if p["family"] == "MBARI Pacific Sound":
            old_days.update(
                span_days(p["utc"], int(p["source_frames"]) / int(p["source_header_hz"]))
            )
    extension_days = {
        dt.date.fromisoformat(p["day"]) for p in selected.values() if p["family"] == "pacific_sound"
    }
    save(
        out / "mbari_days.json",
        dict(
            release=checksum,
            original=proof["release"],
            excluded=sorted(d.isoformat() for d in old_days | extension_days),
        ),
    )
    used = {k: v for k, v in selected.items() if v["role"] == "train" and v["family"] == "dori_onc"}
    boxes = {}
    reasons = Counter()
    for p in rows(root):
        key = p["source_id"]
        if key not in used:
            continue
        rec0 = used[key]
        if (
            p["revision"] != REV
            or p["sha256"] != rec0["source_sha"]
            or not p["path_in_source"].startswith("train_")
            or p["hydrophone_id"] != rec0["station"]
            or p["recording_start_utc"][:10] != rec0["day"]
        ):
            raise ValueError("training source identity")
        data, skipped = labels(p["annotations"])
        reasons.update(skipped)
        if key in boxes and boxes[key] != data:
            raise ValueError("ambiguous catalogue")
        boxes[key] = data
    if set(boxes) != set(used):
        raise ValueError("missing annotations")

    def audit_offsets(pair):
        key, r = pair
        path = Path(r["receipt"])
        validate_path(path, "receipts")
        if sha256(path) != r["receipt_hash"]:
            raise ValueError("changed decode receipt")
        raw = read(path)
        frames = int(raw["decoded_frames"])
        if (
            not raw["full_decode_verified"]
            or raw["sample_rate_hz"] != RATE
            or raw["source_sha256"] != r["source_sha"]
            or raw["source"]["source_id"] != key
            or len(raw["segments"]) != r["n"]
            or [raw["segments"][j]["start_frame"] for j in r["slots"]] != r["frames"]
        ):
            raise ValueError("unverified sample placement")
        return key, frames, float(raw["source"]["duration_estimate_seconds"])

    durations = {}
    different = 0
    last = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for key, frames, estimate in pool.map(audit_offsets, used.items()):
            durations[key] = frames / RATE
            different += abs(durations[key] - estimate) > 0.01
            if time.monotonic() - last > 55:
                log("receipt", n=len(durations), total=len(used), errors=0)
                last = time.monotonic()
    if set(durations) != set(used):
        raise ValueError("duration coverage")
    counts = Counter()
    groups = set()
    selected_count = known = contained = 0
    record_count = 0
    dst = out / "human_train_2p5.csv"
    with dst.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "parent",
                "station",
                "day",
                "pack",
                "byte_offset",
                "byte_count",
                "member_sha256",
                "packed_start_16k",
                "original_start_16k",
                "frames_16k",
                "taxa",
                "source_sha",
                "revision",
            ]
        )
        for key, p in used.items():
            intervals = [m for m in boxes[key] if m[1] <= round((durations[key] + 0.01) * RATE)]
            reasons["out_of_bounds"] += len(boxes[key]) - len(intervals)
            if len(p["slots"]) != len(p["frames"]):
                raise ValueError("missing offsets")
            if sorted(set(p["slots"])) != p["slots"]:
                raise ValueError("repeated slots")
            first = True
            for slot, frame in zip(p["slots"], p["frames"]):
                if frame < 0 or frame + 2 * WIDTH > round(durations[key] * RATE):
                    raise ValueError("source alignment")
                for i in (0, WIDTH):
                    start = frame + i
                    selected_count += 1
                    if not any(
                        left_frame < start + WIDTH and h > start for left_frame, h, _ in intervals
                    ):
                        continue
                    known += 1
                    ns = hits(intervals, start)
                    if not ns:
                        continue
                    if first:
                        record_count += 1
                        first = False
                    groups.add((p["station"], p["day"]))
                    contained += 1
                    counts["|".join(ns)] += 1
                    w.writerow(
                        [
                            p["id"],
                            p["station"],
                            p["day"],
                            p["pack"],
                            p["offset"],
                            p["bytes"],
                            p["packed_sha"],
                            slot * 2 * WIDTH + i,
                            start,
                            WIDTH,
                            "|".join(ns),
                            p["source_sha"],
                            REV,
                        ]
                    )
    old_result = read(previous_index / "dori.json")
    if (
        selected_count != rec["windows"]["dori_onc/train"]
        or not contained
        or old_result["hashes"]["dori_train_2p5"] != sha256(previous_index / "dori_train_2p5.csv")
    ):
        raise ValueError("training exposure")
    save(
        out / "index.json",
        dict(
            catalogue=proof["catalogue_hash"],
            release=checksum,
            human=sha256(dst),
            mbari=sha256(out / "mbari_days.json"),
            hours=contained / 1440,
            selected=selected_count,
            overlap=known,
            contained=contained,
            groups=len(groups),
            original=old_result["windows"],
            original_hash=old_result["hashes"]["dori_train_2p5"],
            total_contained=old_result["windows"] + contained,
            by_taxa=dict(counts),
            duration_corrected=different,
            parents=record_count,
            excluded=dict(reasons),
            license="CC BY 4.0",
        ),
    )
    log("index_verified", parents=record_count, contained=contained, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("release", type=Path)
    p.add_argument("checksum")
    p.add_argument("audit", type=Path)
    p.add_argument("previous_index", type=Path)
    run(**vars(p.parse_args()), out=Path(os.environ["MMB_OUT"]))
