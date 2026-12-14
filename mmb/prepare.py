"""Rebuild the protected cohorts from original audio and annotation files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np
import soundfile as sf

from .owner import owner
from .io import key, log, rows, save, sha256, write_rows

ROLES = {
    "train": [2, 21, 39, 32, 9, 17, 3, 19, 20, 23, 13, 37, 38, 24, 33, 16, 29, 22, 11],
    "dev": [5, 35, 28, 12, 8, 1],
    "calibration": [6, 27, 10, 14, 25, 4],
    "test": [30, 34, 15, 18, 26, 31, 7, 36],
}
TYPES = [f"K{i}" for i in (1, 4, 5, 7, 10, 12, 13, 14, 17, 21, 27)]
ONE = 1_000_000_000


def require(test, detail):
    if not test:
        raise ValueError(detail)


def table(path, delimiter="\t"):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def inspect_audio(path, expected=None, channel=0):
    """Hash complete file and decoded selected channel, even for large WAVs."""
    require(path.is_file() and not path.is_symlink(), f"missing file or link: {path.name}")
    digest = sha256(path)
    require(expected is None or digest == expected, f"source checksum: {path.name}")
    h = hashlib.sha256()
    frames = 0
    with sf.SoundFile(path) as src:
        require(0 <= channel < src.channels and len(src) > 0, "invalid channel or length")
        for buf in src.blocks(blocksize=262144, dtype="float32", always_2d=True):
            a = np.ascontiguousarray(buf[:, channel], dtype="<f4")
            require(np.isfinite(a).all(), "non-finite signal")
            h.update(a)
            frames += len(a)
        require(frames == len(src), f"truncated: {path.name}")
        return dict(path=str(path), sha256=digest, pcm_f32=h.hexdigest(), rate=src.samplerate,
                    frames=frames, duration_ns=round(frames * ONE / src.samplerate),
                    channel=channel, channels=src.channels, encoding=src.subtype)


def parallel(fn, inputs, workers):
    start = last = time.monotonic()
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(fn, inputs):
            records.append(record)
            if time.monotonic() - last > 55:
                last = time.monotonic()
                log("decoded", count=len(records), seconds=last-start)
    return records


def watkins_roles(years, year, exceptional):
    require(len(years) == 10, "Watkins year support")
    rel = (years.index(year) - np.arange(10)) % 10
    return [("test" if r == 0 else "excluded" if exceptional else "dev" if r == 1 else
             "calibration" if r == 2 else "train") for r in rel]


def clicks(args):
    root = args.bench / "dominica/raw"
    annotations = root / "Annotations_Dominica.csv"
    times = defaultdict(list)
    for name, t in (list(row.values())[:2] for row in table(annotations, ",")):
        times[Path(name.strip()).name].append(Decimal(t))
    require(sum(map(len, times.values())) == 28300, "unexpected Dominica source row count")
    items = [(root / f"Signal_parts/SW_{i}_filtered.wav", role)
             for role, ids in ROLES.items() for i in ids]
    items += [(p, "night") for p in sorted((root / "Noise_parts").glob("*.wav"))]
    require(len(items) == 82 and set(times) == {p.name for p, r in items if r != "night"},
            f"Dominica sources: {len(items)}, {len(times)}")
    ann_hash = sha256(annotations)

    def dominica(item):
        path, role = item
        rec = inspect_audio(path)
        fs = rec["rate"]
        require(fs == 156250, "Dominica sample rate")
        valid = [round(t * fs) for t in times[path.name] if t.is_finite() and 0 <= t * fs < rec["frames"]]
        samples = sorted(set(valid))
        identifier = key("D", path.stem)
        return dict(**rec, id=identifier, archive="D", group="night" if role == "night" else identifier,
                    group_basis="file_conditional", role=role, annotation_sha=ann_hash, original=path.stem,
                    toa_ns=[round(t * ONE / fs) for t in samples], raw=len(times[path.name]),
                    invalid=len(times[path.name]) - len(valid), duplicates=len(valid) - len(samples),
                    coverage="provider_noise" if role == "night" else "points",
                    bandwidth="unknown_filtered", full_coverage_verified=False)

    dom = parallel(dominica, items, args.workers)
    counts = {r: sum(len(d["toa_ns"]) for d in dom if d["role"] == r) for r in ROLES}
    log("dominica", counts=counts, invalid=sum(d["invalid"] for d in dom),
        duplicates=sum(d["duplicates"] for d in dom))
    require(sum(counts.values()) == 28249 and counts["test"] == 5766, counts)
    require(len({r["pcm_f32"] for r in dom}) == len(dom), "Dominica duplicate")
    source = args.review / "marine-mammal-bench/rate-provenance-v1/watkins_click_archive_parents.tsv"
    parents = {r["clip_id"]: r for r in table(source)}
    index = list(table(args.review / "MarineMammalBench_Watkins_clicks_v1.tsv"))
    require(len(parents) == len(index) == 38, "Watkins manifest length")
    years = sorted({r["date_key"][:4] for r in index})

    def watkins(r):
        cid = r["clip_id"]
        p = parents[cid]
        rec = inspect_audio(args.watkins / r["wav_rel"], r["wav_sha256"])
        parent = inspect_audio(args.watkins / p["archive_wav_rel"], p["archive_wav_sha256"])
        require((rec["rate"], rec["frames"]) == (int(r["sample_rate_hz"]), int(r["frames"])), cid)
        ann = args.watkins / r["raven_rel"]
        require(sha256(ann) == r["raven_sha256"] and ".q." not in ann.name, cid)
        points = sorted(round(Decimal(v["Begin Time (s)"]) * ONE)
                        for v in table(ann) if v["View"].strip() == "Waveform 1")
        require(len(points) == int(r["click_count"]) and 0 <= points[0] <= points[-1] < rec["duration_ns"],
                f"{cid} annotation mismatch: {len(points)}")
        special = cid == "19720806a"
        require(int(r["timing_curve"]) == int(r["watkins_fit_eligible"]) == int(not special), cid)
        return dict(**rec, id=key("W", cid), original=cid, archive="W", parent=parent, shift_ns=0,
                    group=r["date_key"], tape=p["archive_stem"][:5], year=r["date_key"][:4],
                    roles=watkins_roles(years, r["date_key"][:4], special),
                    toa_ns=points, annotation_sha=r["raven_sha256"], strict=not special,
                    coverage="points", full_coverage_verified=False, bandwidth="header_only")

    wat = parallel(watkins, index, args.workers)
    require(len({r["group"] for r in wat}) == 11 and len({r["pcm_f32"] for r in wat}) == 38,
            "Watkins group or duplicate check")
    require((sum(len(r["toa_ns"]) for r in wat), sum(len(r["toa_ns"]) for r in wat if r["strict"])) ==
            (1738, 1660), "Watkins annotations")
    return dom + wat


def hiceas(args):
    root = args.bench / "beans_hiceas/extracted"
    files, roles, selected = {}, defaultdict(Counter), {}
    order = ("train", "dev", "test")
    for role, name in zip(order, ("train", "valid", "test")):
        for row in rows(root / (name + ".jsonl")):
            wav = Path(row["path"]).name
            if wav in files:
                require(files[wav] == row, "conflicting duplicate ID")
                continue
            files[wav] = row
            roles[wav.split("_")[1]][role] += 1
            selected[wav] = role
    view = args.review / "marine-mammal-bench/dataset-views-v1/hiceas_day_split.tsv"
    reference = {r["recording"]: r for r in table(view)}
    require(len(files) == 677 and files.keys() == reference.keys(), "HICEAS membership")
    days = {day: max(order, key=lambda r: count[r]) for day, count in roles.items()}

    def one(wav):
        f = inspect_audio(root / "wav" / wav)
        require(f["rate"] == 22050 and f["frames"] == int(reference[wav]["frames"]), wav)
        day = wav.split("_")[1]
        role = days[day]
        require(role == reference[wav]["day_grouped_role"], "HICEAS day assignment")
        events = [(round(Decimal(str(a["st"])) * ONE), round(Decimal(str(a["ed"])) * ONE))
                  for a in files[wav]["annotations"] if int(a["label"]) == 1]
        labels = []
        for j in range(0, f["frames"] - 10 * f["rate"] + 1, 5 * f["rate"]):
            t = round(j * ONE / f["rate"])
            labels.append(int(any(5 * (min(b, t + 10*ONE) - max(a, t)) > min(10*ONE, b-a)
                                  for a, b in events)))
        require((len(labels), sum(labels)) == tuple(int(reference[wav][k]) for k in ("n_windows", "n_positive")),
                f"HICEAS labels {wav}")
        return dict(**f, id=key("H", wav), group=day, old_role=selected[wav], role=role, labels=labels,
                    events=events)

    data = parallel(one, sorted(files), args.workers)
    for role, expected in zip(order, [(26, 413, 4523, 198), (6, 132, 1452, 513), (8, 132, 1452, 393)]):
        sub = [r for r in data if r["role"] == role]
        got = (len({r["group"] for r in sub}), len(sub), sum(len(r["labels"]) for r in sub),
               sum(sum(r["labels"]) for r in sub))
        require(got == expected, (role, got))
    return data


def field(args):
    view = args.review / "marine-mammal-bench/avacha-v1/field_folds.tsv"

    def one(r):
        path = args.orca / r["recording_relative_path"]
        f = inspect_audio(path, r["wav_sha256"])
        ann = path.parent.parent / "annotations" / (path.stem + ".txt")
        require(sha256(ann) == r["raven_table_sha256"], "Raven hash")
        data = sorted((round(Decimal(a["Begin Time (s)"]) * ONE), round(Decimal(a["End Time (s)"]) * ONE),
                       a["Annotation"].strip().upper()) for a in table(ann))
        events = []
        for i, (a, b, label) in enumerate(data):
            require(0 <= a < b <= f["duration_ns"] and label in TYPES, "invalid call")
            others = [k for j, (c, d, k) in enumerate(data) if i != j and a < d and c < b]
            events.append(dict(start=a, end=b, label=label, isolated=not others,
                               usable=all(k == label for k in others)))
        require(len(data) == int(r["n_events"]) and sum(e["usable"] for e in events) == int(r["n_single_label"]),
                "Raven count")
        return dict(**f, id=key("A", f["sha256"]), group=r["held_out_day"],
                    annotation_sha=r["raven_table_sha256"], events=events)

    data = parallel(one, list(table(view)), args.workers)
    all_events = [e for r in data for e in r["events"]]
    by_type = Counter(e["label"] for e in all_events if e["usable"])
    require(len(data) == owner()["files"] and len({r["group"] for r in data}) == owner()["days"] and
            len(all_events) == owner()["events"] and
            sum(e["isolated"] for e in all_events) == owner()["isolated"] and
            [by_type[k] for k in TYPES] == owner()["support"], by_type)
    return data


def clips(args):
    root = args.orca / "animal_spot_trainingfiles"
    index = root / "manifests/audio_files.jsonl"
    require(sha256(index) == owner()["manifest"],
            "unrecognized training manifest")

    def one(row):
        path = root / row["member"]
        require(path.resolve().is_relative_to(root.resolve()), "out of scope clip")
        f = inspect_audio(path, row["sha256"])
        require(f["frames"] == row["frames"] and f["rate"] == row["sample_rate_hz"], "clip metadata")
        return dict(**f, id=key("O", row["member"]), original=path.stem, label=row["class_from_archive"])

    data = parallel(one, list(rows(index)), args.workers)
    require(len(data) == owner()["clips"] and sum(r["label"] == "noise" for r in data) == owner()["background"], "clip count")
    return sorted(data, key=lambda r: r["path"])


def species(args):
    root = args.bench / "beans_watkins/extracted"
    index = list(table(root / "annotations.csv", ","))
    view = args.review / "marine-mammal-bench/dataset-views-v1/watkins_species_rates.tsv"
    reference = {r["path"]: r for r in table(view)}
    require(len(reference) == 1579, "species reference")

    def one(row):
        p = row["path"]
        f = inspect_audio(root / p)
        return dict(**f, id=key("S", p), original=p, label=row["species"], tape=Path(p).name[:5])

    data = parallel(one, sorted(index, key=lambda r: r["path"]), args.workers)
    by_pcm = defaultdict(set)
    for r in data:
        by_pcm[r["pcm_f32"]].add(r["label"])
    cleaned = [r for r in data if len(by_pcm[r["pcm_f32"]]) == 1 and "weddell" not in r["label"].lower()]
    tapes = defaultdict(set)
    for r in cleaned:
        tapes[r["label"]].add(r["tape"])
    selected = [r for r in cleaned if len(tapes[r["label"]]) > 1]
    missing = reference.keys() ^ {r["original"] for r in selected}
    rejected = [r for r in data if r["original"] not in reference]
    write_rows(args.out / "species_exclusions.jsonl", rejected)
    require(not missing and len(selected) == 1579, ("cohort difference", len(missing), sorted(missing)[:4]))
    for r in selected:
        check = reference[r["original"]]
        require(r["label"] == check["species"] and r["rate"] == int(check["source_header_hz"]) and
                r["tape"] == check["tape_group"], "species label, tape or rate")
    require(len({r["label"] for r in selected}) == 29 and len({r["tape"] for r in selected}) == 146, "species")
    return selected


COHORTS = {fn.__name__: fn for fn in (clicks, species, hiceas, field, clips)}


def main():
    parser = argparse.ArgumentParser()
    for arg in ("bench", "orca", "watkins", "review", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="+", choices=COHORTS, default=list(COHORTS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log("start", workers=args.workers, cohorts=args.only)
    summary = {}
    for name in args.only:
        try:
            records = COHORTS[name](args)
            require(len({r["id"] for r in records}) == len(records), "duplicate ID")
            digest = write_rows(args.out / (name + ".jsonl"), records)
            summary[name] = dict(n=len(records), sha256=digest, rates=sorted({r["rate"] for r in records}),
                                 seconds=sum(r["duration_ns"] for r in records) / ONE)
        except Exception as e:
            import traceback
            traceback.print_exc()
            summary[name] = dict(error=str(e)[:300])
        log(name, **summary[name])
        save(args.out / "cohorts.json", summary)
    if any("error" in r for r in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
