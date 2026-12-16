"""Separate positive/unlabelled training dates from equal-budget SSL candidates."""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from mmb.io import log, read, rows, save, sha256, write_rows

from .scale_source import REV, previous

RATE = 16000
SIZE = 40000
TRAIN = 410400
BASE = 432000
TARGET = 432000
TOTAL = 1389600
WHALES = (
    "orca",
    "humpback",
    "pacific white sided dolphin",
    "false killer whale",
    "sperm whale",
    "northern right whale dolphin",
    "fin whale",
    "minke",
)
ARMS = ("uniform300", "ranked300")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def date_bucket(key):
    return int(hashlib.sha256(("2027:" + key).encode()).hexdigest(), 16) % 5


def buffer(days):
    return {
        (date.fromisoformat(d) + timedelta(days=k)).isoformat() for d in days for k in (-1, 0, 1)
    }


def date_range(row):
    start = datetime.fromisoformat(row["utc"].replace("Z", "+00:00"))
    final = start + timedelta(
        seconds=int(row["source_frames"]) / int(row["source_header_hz"]) - 1e-6
    )
    return {
        (start.date() + timedelta(days=k)).isoformat()
        for k in range((final.date() - start.date()).days + 1)
    }


def manual(items, last):
    spans = set()
    unknown = False
    for a in items:
        if a.get("species_label_source") != "DORI (human-generated)":
            continue
        require(a.get("license") == "CC BY 4.0", "annotation rights")
        name = (a.get("species_label_clean") or "").strip().lower()
        if name == "noise":
            continue
        try:
            lo, hi = float(a["segment_start"]), float(a["segment_end"])
        except (ValueError, KeyError, TypeError):
            unknown = True
            continue
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo < hi <= last + 0.01):
            unknown = True
            continue
        spans.add((round(lo * RATE), min(round(last * RATE), round(hi * RATE)), name))
    return sorted(spans), unknown


def pu(spans, unknown, start):
    stop = start + SIZE
    names = sorted(
        {name for lo, hi, name in spans if name in WHALES and lo <= start and stop <= hi}
    )
    if names:
        return 1, names
    if unknown or any(lo < stop + 5 * RATE and hi > start - 5 * RATE for lo, hi, _ in spans):
        return 0, []
    return 2, []


def sanjuan(folder, external, dst):
    import soundfile as sf
    from scipy.signal import resample_poly

    path = external / "orcas.jsonl"
    ref = read(external / "summary.json")["orcas"]
    require(ref["hash"] == sha256(path) and ref["duplicates"] == 0, "external version")
    clips = list(rows(path))
    require(len({x["pcm"] for x in clips}) == len(clips) == 9600, "external collisions")
    chosen = [r for r in clips if r["file"].split("/")[1] in ("val", "test")]
    require(len(chosen) == 1600, "external coverage")
    work = np.lib.format.open_memmap(
        dst / "sentinel.npy", mode="w+", dtype="<f4", shape=(1600, SIZE)
    )
    with zipfile.ZipFile(folder / "data.zip") as f:
        for i, r in enumerate(chosen):
            x, hz = sf.read(io.BytesIO(f.read(r["file"])), dtype="float32")
            require(
                hz == 64000 and x.shape == (192000,) and hashlib.sha256(x).hexdigest() == r["pcm"],
                "external PCM",
            )
            work[i] = resample_poly(resample_poly(x[16000:-16000], 1, 2), 1, 2)
            if (i + 1) % 400 == 0:
                log("sentinel", count=i + 1, errors=0)
    require(np.isfinite(work).all(), "external samples")
    work.flush()
    del work
    return dict(digest=sha256(dst / "sentinel.npy"), source=ref["hash"], n=len(chosen))


def build(base, catalogue, original, extension, expected, dst):
    old = previous(base)
    check = read(original / "dori.json")
    require(
        sha256(catalogue) == check["catalogue_hash"]
        and sha256(base / "windows.jsonl") == check["release"],
        "catalogue",
    )
    meta = read(extension / "checked.json")
    require(
        sha256(extension / "checked.json") == expected
        and sha256(extension / "selected.jsonl") == meta["parents"],
        "frozen release",
    )
    extra = list(rows(extension / "selected.jsonl"))
    require(len(extra) == meta["files"], "extension size")
    order = sorted(old, key=lambda p: p["parent_id"])
    by_id = {r["parent_id"]: i for i, r in enumerate(order)}
    require(len(by_id) == len(old), "base identities")
    dori = [p for p in order if p["family"] == "DORI-ONC"]
    blocked = buffer(set().union(*(date_range(p) for p in dori)))
    parent_by_filename = {
        Path(p["source_uri"].split("?")[0]).name: p for p in dori if p["split"] == "train"
    }
    require(
        len(parent_by_filename) == sum(p["split"] == "train" for p in dori), "ambiguous original"
    )
    source_train = {}
    for entry in rows(catalogue):
        name = Path(entry["path_in_source"]).name
        if name not in parent_by_filename:
            continue
        p = parent_by_filename[name]
        require(
            p["source_sha256"] == entry["sha256"]
            and p["revision"] == entry["revision"] == REV
            and p["utc"][:10] == entry["recording_start_utc"][:10],
            "source labels",
        )
        key = p["parent_id"]
        label = manual(entry["annotations"], int(p["parent_n_samples_32k"]) / 32000)
        values = label, entry["hydrophone_id"], entry["path_in_source"].startswith("train_")
        require(key not in source_train or values == source_train[key], "ambiguous labels")
        source_train[key] = values
    require(len(source_train) == len(parent_by_filename), "unmatched sources")
    date_groups = defaultdict(set)
    for p in dori:
        date_groups[p["group_id"]].update(date_range(p))
    train_dates = {p["utc"][:10] for p in dori if p["split"] == "train"}
    dev = {d for d in train_dates if date_bucket(d) == 0}
    hold = buffer(dev)
    original_hashes = {p["source_sha256"] for p in old}
    require(
        not {e["source_sha"] for e in extra if e.get("source_sha")} & original_hashes,
        "reused recording",
    )
    names = []
    group_ids = {}
    local_roles = {}
    rejected = Counter()

    def gid(name):
        return group_ids.setdefault(name, len(group_ids))

    def parent_info(key, version, family, station, day, group, digest, revision, role):
        names.append(
            dict(
                key=key,
                version=version,
                family=family,
                station=station,
                day=day,
                group=group,
                source_sha=digest,
                revision=revision,
                role=role,
            )
        )

    for p in order:
        key, d, group, family = p["parent_id"], p["utc"][:10], p["group_id"], p["family"]
        station = p.get("hydrophone") or group
        role = "reserve"
        if p["split"] == "train":
            if family == "DORI-ONC":
                labels, station, ok = source_train[key]
                if not ok:
                    role = "non_training_origin"
                elif len(date_groups[group]) != 1:
                    role = "calendar_conflict"
                elif d in dev:
                    role = "filter_dev"
                elif d in hold:
                    role = "filter_embargo"
                else:
                    role = "filter_fit"
            elif family.lower().startswith("orcasound") and date_range(p) & blocked:
                role = "pool_embargo"
            else:
                role = "candidate"
        local_roles[key] = role
        parent_info(
            key,
            "original",
            family,
            station,
            d,
            "original/" + family + "/" + group,
            p["source_sha256"],
            p["revision"],
            role,
        )
    pid = np.full(TOTAL, -1, np.int32)
    start = np.full(TOTAL, -1, np.int64)
    strata = np.full(TOTAL, -1, np.int32)
    learn = np.zeros(TOTAL, np.int8)
    marked = defaultdict(Counter)
    group_support = defaultdict(set)
    n = val = 0
    for r in rows(base / "windows.jsonl"):
        key = r["parent_id"]
        i = by_id[key]
        p = order[i]
        require(
            r["split"] == p["split"]
            and r["source_sha256"] == p["source_sha256"]
            and r["n_samples_32k"] == 2 * SIZE
            and r["start_sample_32k"] % 2 == 0,
            "window index",
        )
        if r["split"] == "train":
            slot = n
            n += 1
        else:
            require(r["split"] == "validation", "unexpected split")
            slot = TRAIN + val
            val += 1
        pid[slot] = i
        start[slot] = r["start_sample_32k"] // 2
        role = local_roles[key]
        if role in ("filter_fit", "filter_dev"):
            label, which = pu(*source_train[key][0], start[slot])
            if label:
                learn[slot] = label + 2 * int(role == "filter_dev")
                if label == 1:
                    marked[role].update(which)
                    group_support[role].add(names[i]["day"])
            else:
                rejected["ambiguous_or_guard"] += 1
        elif role == "candidate":
            strata[slot] = gid(names[i]["group"])
        else:
            rejected[role] += 1
    require(n == TRAIN and val == BASE - TRAIN, "base duration")
    pos = BASE
    for r in extra:
        if r["role"] != "train":
            continue
        key = r["id"]
        family = r["family"]
        require(family in ("dori_onc", "pacific_sound") and key not in by_id, "extension key")
        i = len(names)
        by_id[key] = i
        role = "pool_embargo" if family == "dori_onc" and r["day"] in blocked else "candidate"
        group = "extra/" + family + "/" + r["station"] + "/" + r["day"]
        parent_info(
            key,
            "additional",
            family,
            r["station"],
            r["day"],
            group,
            r.get("source_sha"),
            REV if family == "dori_onc" else None,
            role,
        )
        require(
            len(r["frames"]) == len(r["slots"]) and r["slots"] == sorted(set(r["slots"])),
            "index layout",
        )
        m = len(r["slots"]) * 2
        pid[pos : pos + m] = i
        start[pos : pos + m] = (np.asarray(r["frames"], np.int64)[:, None] + [0, SIZE]).reshape(-1)
        if role == "candidate":
            strata[pos : pos + m] = gid(group)
        else:
            rejected[role] += m
        pos += m
    require(pos == TOTAL and pid.min() >= 0 and start.min() >= 0, "unmapped slot")
    idx = np.lexsort((start, pid))
    require(
        not ((np.diff(pid[idx]) == 0) & (np.diff(start[idx]) < SIZE)).any(), "overlapping windows"
    )
    require(
        not np.any((learn > 0) & (strata >= 0)) and np.sum(strata >= 0) >= TARGET,
        "insufficient support",
    )
    log(
        "filter_geometry",
        windows=TOTAL,
        eligible=int(np.sum(strata >= 0)),
        rejected=dict(rejected),
        errors=0,
    )
    audit = dict(
        excluded=dict(rejected),
        fit=Counter(map(int, learn[learn > 0])),
        positive_dates={k: len(v) for k, v in group_support.items()},
        taxa=dict(marked),
        active_groups=len(group_ids),
        parents=len(names),
        candidates=int((strata >= 0).sum()),
        source_roles=Counter(t["role"] for t in names),
        base=check["release"],
        extension=expected,
        calendar=sorted(blocked),
        manual=check["catalogue_hash"],
    )
    save(dst / "support.json", audit)
    for side, k, need, dates in [("filter_fit", 1, 200, 10), ("filter_dev", 3, 40, 5)]:
        require(
            audit["fit"][k] >= need
            and audit["fit"][k + 1] >= audit["fit"][k]
            and len(group_support[side]) >= dates,
            "insufficient " + side,
        )
    for field in ("key", "group", "source_sha", "day"):
        sets = [{e[field] for e in names if e["role"] == r} for r in ("filter_fit", "filter_dev")]
        require(not sets[0] & sets[1], "role intersection " + field)
    audit.update(
        roster=write_rows(dst / "parents.jsonl", names),
        groups=write_rows(
            dst / "groups.jsonl", (dict(index=i, label=key) for key, i in group_ids.items())
        ),
    )
    np.savez_compressed(dst / "roles.npz", parent=pid, frame=start, group=strata, label=learn)
    audit.update(index=sha256(dst / "roles.npz"))
    return audit


def main():
    parser = argparse.ArgumentParser()
    for arg in ("base", "catalogue", "original", "extension", "external", "san", "target"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("expected")
    args = parser.parse_args()
    dst = args.target
    dst.mkdir(exist_ok=False, parents=True)
    log("filter_roles_start", expected=args.expected)
    meta = build(args.base, args.catalogue, args.original, args.extension, args.expected, dst)
    meta["external"] = sanjuan(args.san, args.external, dst)
    save(dst / "verified.json", meta)
    save(
        Path(__import__("os").environ["MMB_OUT"]) / "ready.json",
        dict(roles=sha256(dst / "verified.json"), candidates=meta["candidates"]),
    )
    log("filter_roles_ready", errors=0, roles=sha256(dst / "verified.json"))


if __name__ == "__main__":
    main()
