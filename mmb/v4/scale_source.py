"""Qualify existing 16 kHz archives for a nested scale experiment. No new downloads."""

import csv
import datetime as dt
import hashlib
import io
import os
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from mmb.io import log, read, rows, save, sha256, write_rows

FAMILIES = {"dori_onc": "DORI-ONC", "pacific_sound": "MBARI Pacific Sound"}
HZ = 16000
UNIT = 80000
CAP = 3600  # 5 h in 5 s units, per group
REV = "0abd944798351c1e251dd4c37c25e5c86ee13d71"


def paths():
    base = Path(os.environ["MMB_Y"]) / "datasets"
    return (
        base / "marine-mammal-bench/legacy16",
        base / "marine-mammal-bench/ssl300-random-v2/release",
    )


def order(name):
    return hashlib.sha256(("mmb4/2027/" + name).encode()).hexdigest()


def previous(root):
    if sha256(root / "parents.tsv") != read(root / "acceptance.json")["parents_sha"]:
        raise ValueError("original parents")
    with (root / "parents.tsv").open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def days(date):
    return (date + dt.timedelta(days=d) for d in (-1, 0, 1))


def descriptor(r):
    family = r["source_key"]
    s = r["source"]
    n = r["segment_count"]
    if family == "dori_onc":
        if (
            not s["path_in_source"].startswith("train_")
            or s["revision"] != REV
            or not s["annotations"]
            or any(a.get("license") != "CC BY 4.0" for a in s["annotations"])
        ):
            raise ValueError("provenance")
        start = dt.datetime.fromisoformat(s["recording_start_utc"].replace("Z", "+00:00"))
        if start.utcoffset() != dt.timedelta(0):
            raise ValueError("timezone")
        day = start.date()
        if (start + dt.timedelta(seconds=s["duration_estimate_seconds"] - 1e-6)).date() != day:
            raise ValueError("crosses_midnight")
        station = s["hydrophone_id"]
        if s["session_id"] != station + ":" + day.strftime("%Y%m%d"):
            raise ValueError("calendar")
        license = "CC BY 4.0"
    elif family == "pacific_sound":
        if (
            not s["source_id"].startswith("s3://pacific-sound-16khz/")
            or s.get("license") != "CC-BY-4.0"
        ):
            raise ValueError("provenance")
        day = dt.datetime.strptime(s["session_id"], "%Y%m%d").date()
        if "MARS-" + day.strftime("%Y%m%d") + "T000000Z" not in s["source_id"]:
            raise ValueError("MBARI_calendar")
        station = "MARS"
        license = s["license"]
    else:
        raise ValueError("family")
    if n <= 0 or r["duration_seconds"] != n * 5 or s["source_id"] != r["source_id"]:
        raise ValueError("duration")
    return dict(
        id=order(r["source_id"]),
        family=family,
        source_id=r["source_id"],
        license=license,
        day=day.isoformat(),
        station=station,
        n=n,
        source_sha=s.get("sha256"),
        tar=r["tar_path"],
        receipt=r["receipt_path"],
        source_url=s["url"].split("?")[0],
    )


def inventory():
    legacy, root = paths()
    old = previous(root)
    times = defaultdict(set)
    held = defaultdict(set)
    valblock = defaultdict(set)
    for p in old:
        day = dt.date.fromisoformat(p["utc"][:10])
        start = dt.datetime.fromisoformat(p["utc"].replace("Z", "+00:00"))
        last = (
            start
            + dt.timedelta(seconds=int(p["source_frames"]) / int(p["source_header_hz"]) - 1.0e-6)
        ).date()
        for ref in {day, last}:
            times[p["family"]].add(ref)
            held[p["family"]].update(days(ref))
            if p["split"] == "validation":
                valblock[p["family"]].update(days(ref))
    names = {Path(r["source_uri"].split("?")[0]).name for r in old}
    hashes = {r["source_sha256"] for r in old}
    manifest = legacy / "prepared/prepared_manifest.jsonl"
    digest = sha256(manifest)
    if digest != read(legacy / "index/split.json")["prepared_manifest_sha256"]:
        raise ValueError("inventory digest")
    excluded = Counter()
    group = Counter()
    items = []
    for r in rows(manifest):
        k = r["source_key"]
        if k not in FAMILIES:
            continue
        s = r["source"]
        try:
            if s.get("sha256") in hashes or Path(s["path_in_source"]).name in names:
                raise ValueError("parent")
            row = descriptor(r)
            t = dt.date.fromisoformat(row["day"])
            row["validation_ok"] = t not in held[FAMILIES[k]]
            if t in times[FAMILIES[k]] or t in valblock[FAMILIES[k]]:
                raise ValueError("day")
        except ValueError as e:
            excluded[k + "/" + str(e)] += 1
            continue
        items.append(row)
        group[k, row["station"], row["day"]] += row["n"]
    if len(items) != len({r["id"] for r in items}):
        raise ValueError("duplicate identifier")
    meta = dict(
        manifest=digest,
        excluded=excluded,
        counts=Counter(r["family"] for r in items),
        hours={
            k: sum(min(CAP, n) for (z, _, _), n in group.items() if z == k) / 720 for k in FAMILIES
        },
    )
    return sorted(items, key=lambda r: r["id"]), meta


def validate_path(path, key):
    root = paths()[0] / "prepared"
    if (
        not path.is_relative_to(root / key)
        or ".." in path.parts
        or path.is_symlink()
        or path.resolve() != path
    ):
        raise ValueError("unsafe input path")


def checked(row):
    meta = Path(row["receipt"])
    path = Path(row["tar"])
    validate_path(meta, "receipts")
    validate_path(path, "shards")
    r = read(meta)
    if not (
        r["source"]["source_id"] == row["source_id"]
        and r["status"] == "prepared"
        and r["sample_rate_hz"] == HZ
        and r["channels"] == 1
        and r["subtype"] == "PCM_16"
        and r["tar_path"] == str(path)
        and r["segment_seconds"] == 5
        and r["segment_count"] == len(r["segments"]) == row["n"]
        and r["selected_frames"] == UNIT * row["n"]
        and (not row["source_sha"] or row["source_sha"] == r["source_sha256"])
        and (r["full_decode_verified"] or row["family"] == "pacific_sound")
    ):
        raise ValueError("receipt contract")
    if not r["source_sha256"] and row["family"] == "pacific_sound":
        acq = r["source_acquisition"]
        prefix = r["materialized_source_sha256"]
        if not (
            acq["materialized_kind"] == "uncompressed_wav_source_prefix"
            and acq["source_id"] == row["source_id"]
            and acq["source_etag_verified"]
            and acq["source_etag"] == r["source"]["source_etag"]
            and acq["interval_start_frame"] == 0
            and acq["selected_frames"] == r["decoded_frames"]
            and acq["materialized_sha256"] == prefix
            and acq["byte_range"]
            == [
                acq["original_header_bytes"],
                acq["original_header_bytes"] + r["decoded_frames"] * acq["block_align"] - 1,
            ]
        ):
            raise ValueError("prefix identity")
    else:
        prefix = None
    r["qualified_hash"] = r["source_sha256"] or prefix
    if (
        len(r["qualified_hash"] or "") != 64
        or len(r["tar_sha256"] or "") != 64
        or len(r["normalized_pcm_sha256"] or "") != 64
    ):
        raise ValueError("missing digest")
    if (
        r["source"].get("path_in_source")
        and Path(r["source"]["path_in_source"]).name != Path(row["source_url"]).name
    ):
        raise ValueError("URL mismatch")
    return r


def stream(row, r, probe=None):
    path = Path(row["tar"])
    if probe is None and sha256(path) != r["tar_sha256"]:
        raise ValueError("TAR hash")
    last = -1
    with tarfile.open(path, mode="r:") as tf:
        entries = iter(r["segments"])
        seen = 0
        for member in tf:
            if not member.name.startswith("audio/") or not member.name.endswith(".wav"):
                continue
            seg = next(entries, None)
            if (
                not member.isfile()
                or member.size > 2 * UNIT + 16384
                or seg is None
                or member.name != seg["member"]
                or seg["frames"] != UNIT
                or seg["start_frame"] < last
            ):
                raise ValueError("TAR contents")
            last = seg["start_frame"] + UNIT
            data = tf.extractfile(member).read()
            with sf.SoundFile(io.BytesIO(data)) as f:
                if (len(f), f.channels, f.samplerate, f.subtype) != (UNIT, 1, HZ, "PCM_16"):
                    raise ValueError("format")
                a = f.read(dtype="int16")
            if hashlib.sha256(a.tobytes()).hexdigest() != seg["pcm_sha256"]:
                raise ValueError("PCM integrity")
            yield seg, a
            seen += 1
            if probe and seen >= probe:
                return
    if seen != row["n"]:
        raise ValueError("incomplete TAR")


def compress(x):
    buf = io.BytesIO()
    sf.write(buf, x, HZ, format="FLAC", subtype="PCM_16")
    buf.seek(0)
    test, sr = sf.read(buf, dtype="int16")
    if sr != HZ or not np.array_equal(test, x):
        raise ValueError("lossy round trip")
    return buf.getvalue()


def pilot():
    out = Path(os.environ["MMB_OUT"])
    start = time.monotonic()
    items, meta = inventory()
    log("scale_available", **meta)
    meta["index"] = write_rows(out / "index.jsonl", items)
    meta["probe"] = {}
    for k in FAMILIES:
        results = []
        failures = Counter()
        for row in [q for q in items if q["family"] == k][: 48 if k == "pacific_sound" else 20]:
            try:
                r = checked(row)
            except ValueError as err:
                failures[str(err)] += 1
                continue
            pcm = np.concatenate([a for _, a in stream(row, r, 20)])
            results.append(
                dict(
                    id=row["id"],
                    segments=len(pcm) // UNIT,
                    ratio=len(compress(pcm)) / pcm.nbytes,
                    clipped=float(np.mean((pcm == 32767) | (pcm == -32768))),
                    nonzero=float(np.mean(pcm != 0)),
                    full_decode=r["full_decode_verified"],
                    native=r["native"].get("sample_rate"),
                )
            )
        if results:
            ratios = [t["ratio"] for t in results]
            log(
                "scale_preview",
                family=k,
                n=len(results),
                mean=float(np.mean(ratios)),
                maximum=max(ratios),
            )
        meta["probe"][k] = results
        log("coverage", family=k, failures=failures)
    meta["seconds"] = time.monotonic() - start
    save(out / "pilot.json", meta)
    log("scale_checked", seconds=meta["seconds"], errors=0)


if __name__ == "__main__":
    pilot()
