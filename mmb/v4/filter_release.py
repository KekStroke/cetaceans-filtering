"""Replay a sealed selection and export two ordered manifests sharing the same audio."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from mmb.bandwidth import convert
from mmb.io import log, read, rows, sha256, write_rows

from .assemble import verified
from .filter_draw import choose, describe, hashes
from .filter_roles import ARMS, BASE, RATE, SIZE, TARGET, TOTAL, require
from .scale_source import previous


def unlock(roles, draw, report, expected, lock):
    """A checksum from outside the directory must name each write-once receipt."""
    require(
        sha256(roles / "verified.json") == expected and sha256(draw / "locked.json") == lock,
        "receipts",
    )
    r = read(roles / "verified.json")
    d = read(draw / "locked.json")
    inventory = d["inventory"]
    require(
        inventory["identity"] == expected
        and read(report / "selection.json") == dict(sha256=lock, **d),
        "selection",
    )
    for folder, book, mapping in [
        (roles, r, {"roles.npz": "index", "parents.jsonl": "roster", "groups.jsonl": "groups"}),
        (
            draw,
            d,
            {
                "quotas.jsonl": "groups",
                "scores.npy": "scores",
                "identities.npy": "identities",
                "slots.npz": "slots",
            },
        ),
        (report, inventory, {"detector.json": "report", "accepted.npz": "accepted"}),
    ]:
        for path, key in mapping.items():
            require(sha256(folder / path) == book[key], path)
    roster = list(rows(roles / "parents.jsonl"))
    names = [s["label"] for s in rows(roles / "groups.jsonl")]
    index = dict(np.load(roles / "roles.npz", allow_pickle=False))
    raw = dict(np.load(draw / "slots.npz", allow_pickle=False))
    eligible = raw.pop("eligible")
    dig = np.load(draw / "identities.npy", allow_pickle=False)
    require(
        eligible.dtype == bool and len(eligible) == TOTAL and len(dig) == 1440000,
        "ledger dimensions",
    )
    require(
        int(eligible.sum()) == d["candidates"] and not (index["group"][eligible] < 0).any(),
        "qualification",
    )
    group = np.where(eligible, index["group"], -1)
    score = np.full(TOTAL, np.nan, np.float32)
    score[eligible] = np.load(draw / "scores.npy", allow_pickle=False)
    replay, limits = choose(group, names, score)
    require(set(raw) == set(ARMS) and limits == list(rows(draw / "quotas.jsonl")), "quota replay")
    for name, v in replay.items():
        require(np.array_equal(v, raw[name]) and len(np.unique(dig[v])) == TARGET, "draw replay")
        require(
            describe(v, index["parent"], index["frame"], roster) == d["arms"][name],
            "summary mismatch",
        )
    require(len(np.intersect1d(*raw.values())) == d["overlap"], "bad intersection")
    _, ix, count = np.unique(dig, return_inverse=True, return_counts=True)
    duplicate = count[ix.reshape(-1)[:TOTAL]] > 1
    with np.load(report / "accepted.npz", allow_pickle=False) as labels:
        y = labels["label"]
    require(
        y.shape == (TOTAL,)
        and np.isin(y, [0, 1, 2, 3, 4]).all()
        and not ((y != 0) & ((y != index["label"]) | eligible)).any(),
        "supervised role",
    )
    require(not (duplicate & ((y > 0) | eligible)).any(), "cross-role PCM")
    require(
        int(((index["group"] >= 0) & ~eligible & ~duplicate).sum())
        + int(((index["label"] > 0) & (y == 0) & ~duplicate).sum())
        <= d["quarantine"]["constant"]
        and int(((index["group"] >= 0) & duplicate).sum())
        == d["quarantine"]["repeated_candidates"],
        "PCM accounting",
    )
    return r, d, roster, index, group, dig, raw, limits, y


def locate(base, prior, extra, proof, roster, index):
    """Store portable paths relative to three explicit roots, never machine paths."""
    meta, items = verified(extra, proof["extension"])
    old, entries = verified(prior, meta["parent_release"])
    historical = {s["id"]: s for s in entries}
    original = {s["parent_id"]: s for s in previous(base / "release")}
    require(sha256(base / "release/windows.jsonl") == proof["base"], "original release")
    serial = {s["key"]: j for j, s in enumerate(roster)}
    records = {}
    addresses = np.full(TOTAL, -1, np.int64)
    for key, p in original.items():
        i = serial[key]
        require(p["source_sha256"] == roster[i]["source_sha"], "master identity")
        records[i] = dict(
            root="base",
            path=p["relative_path"],
            offset=0,
            length=int(p["master_bytes"]),
            sha=p["master_sha256"],
            native=32000,
            frames=int(p["block_stop_sample_32k"]) - int(p["block_start_sample_32k"]),
        )
    origin = np.asarray(
        [
            int(original[p["key"]]["block_start_sample_32k"]) if p["version"] == "original" else -1
            for p in roster
        ]
    )
    first = origin[index["parent"][:BASE]]
    require((first >= 0).all() and (first % 2 == 0).all(), "odd block")
    addresses[:BASE] = index["frame"][:BASE] - first // 2
    additional = {}
    j = BASE
    for p in items:
        if p["role"] != "train":
            continue
        key = p["id"]
        i = serial[key]
        require(
            roster[i]["source_sha"] == p.get("source_sha") and roster[i]["day"] == p["day"],
            "source mismatch",
        )
        s = historical.get(key)
        if s is not None:
            require(
                s["pack"] in old["packs"]
                and all(s[k] == p[k] for k in ("packed_sha", "bytes", "n")),
                "reuse",
            )
            original_frame = dict(zip(s["slots"], s["frames"]))
            require([original_frame[k] for k in p["slots"]] == p["frames"], "offset mapping")
        else:
            require(p["pack"] in meta["packs"], "new pack")
            s = p
        require(Path(s["pack"]).name == s["pack"], "pack")
        records[i] = dict(
            root="prior" if key in historical else "extra",
            path=s["pack"],
            offset=s["offset"],
            length=s["bytes"],
            sha=s["packed_sha"],
            native=RATE,
            frames=p["n"] * 2 * SIZE,
        )
        n = 2 * len(p["slots"])
        sl = slice(j, j + n)
        require(
            (index["parent"][sl] == i).all()
            and np.array_equal(
                index["frame"][sl], (np.array(p["frames"])[:, None] + [0, SIZE]).ravel()
            ),
            "frame sequence",
        )
        addresses[sl] = (np.array(p["slots"])[:, None] * (2 * SIZE) + [0, SIZE]).ravel()
        additional[i] = (p, j, n)
        j += n
    lengths = np.asarray(
        [records[k]["frames"] * RATE // records[k]["native"] for k in range(len(roster))]
    )
    require(
        j == TOTAL
        and (addresses >= 0).all()
        and (addresses + SIZE <= lengths[index["parent"]]).all(),
        "slot containment",
    )
    return records, addresses, additional


def decoded(roots, record, addresses, batch=48):
    """Yield mono 16 kHz windows. Resample a 32 kHz master before slicing it."""
    root = Path(roots[record["root"]]).resolve()
    path = root / record["path"]
    require(path.resolve() == path and root in path.parents, "path boundary")
    with path.open("rb") as f:
        f.seek(int(record["offset"]))
        data = f.read(int(record["length"]))
    require(
        len(data) == record["length"] and hashlib.sha256(data).hexdigest() == record["sha"],
        "FLAC checksum",
    )
    with sf.SoundFile(io.BytesIO(data)) as f:
        require(
            f.samplerate == record["native"] and f.channels == 1 and len(f) == record["frames"],
            "file format",
        )
        require(
            (f.samplerate, f.subtype) in ((32000, "PCM_24"), (16000, "PCM_16")), "sample format"
        )
        whole = convert(f.read(dtype="float32"), 32000, RATE) if f.samplerate == 32000 else None
        for j in range(0, len(addresses), batch):
            block = addresses[j : j + batch]
            x = np.empty((len(block), SIZE), np.float32)
            for k, pos in enumerate(block):
                pos = int(pos)
                require(0 <= pos and pos + SIZE <= len(f) * RATE // f.samplerate, "slot bounds")
                if whole is not None:
                    x[k] = whole[pos : pos + SIZE]
                else:
                    if pos != f.tell():
                        f.seek(pos)
                    x[k] = f.read(SIZE, dtype="float32")
            yield j, x


def stream(folder, arm, roots, *, restrict=None, batch=48):
    """Return (positions, audio) in physical order. Positions restore the SSL order."""
    require(arm in ARMS and 0 < batch <= 128, "arm or batch")
    manifest = folder / (arm + ".csv.gz")
    proof = read(folder / "release.json")
    require(
        sha256(folder / "sources.jsonl") == proof["sources"] and sha256(manifest) == proof[arm],
        "manifest drift",
    )
    records = {r["parent"]: r for r in rows(folder / "sources.jsonl")}
    grouped = {}
    with gzip.open(manifest, "rt", encoding="utf8", newline="") as f:
        for j, t in enumerate(csv.DictReader(f)):
            i = int(t["parent"])
            require(
                int(t["position"]) == j
                and records[i]["role"] == "candidate"
                and t["arm"] == arm
                and int(t["frames"]) == SIZE
                and int(t["rate"]) == RATE,
                "manifest row",
            )
            if restrict is None or i in restrict:
                grouped.setdefault(i, []).append(
                    (j, int(t["offset16"]), bytes.fromhex(t["pcm16_sha256"]))
                )
    require(j + 1 == TARGET, "duration")
    for i, items in grouped.items():
        pos, offset, sign = zip(*items)
        for j, x in decoded(roots, records[i], offset, batch):
            sig, valid = hashes(x)
            require(valid.all() and sig.tobytes() == b"".join(sign[j : j + len(x)]), "selected PCM")
            yield np.asarray(pos[j : j + len(x)]), x


def export(folder, roster, index, records, addresses, arms, dig, lock, roots):
    from mmb.io import save

    folder.mkdir(parents=True, exist_ok=False)
    chosen = np.union1d(*arms.values())
    parents = np.unique(index["parent"][chosen])
    result = dict(lock=lock, rate=RATE, frames=SIZE, windows=TARGET, parents=len(parents))
    result["sources"] = write_rows(
        folder / "sources.jsonl", (dict(parent=int(i), **roster[i], **records[i]) for i in parents)
    )
    last = time.monotonic()
    for arm, windows in arms.items():
        target = folder / (arm + ".csv.gz")
        with (
            target.open("xb") as handle,
            gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=2, mtime=0) as file,
            io.TextIOWrapper(file, encoding="utf8", newline="") as f,
        ):
            out = csv.writer(f, lineterminator="\n")
            out.writerow(
                [
                    "arm",
                    "position",
                    "slot",
                    "parent",
                    "stratum",
                    "source_frame16",
                    "offset16",
                    "frames",
                    "rate",
                    "pcm16_sha256",
                ]
            )
            for order, s in enumerate(windows):
                out.writerow(
                    [
                        arm,
                        order,
                        s,
                        index["parent"][s],
                        index["group"][s],
                        index["frame"][s],
                        addresses[s],
                        SIZE,
                        RATE,
                        dig[s].tobytes().hex(),
                    ]
                )
                if order % 10000 == 0 and time.monotonic() - last >= 55:
                    log("manifest", arm=arm, done=order, errors=0)
                    last = time.monotonic()
        result[arm] = sha256(target)
    save(folder / "release.json", result)
    checked = {}
    for arm in ARMS:
        # Exercise both the old full-block conversion and packed 16 kHz members.
        subset = {}
        for i in np.unique(index["parent"][arms[arm]]):
            subset.setdefault((records[i]["root"], roster[i]["family"]), []).append(i)
        sampled = {i for ids in subset.values() for i in (ids[0], ids[len(ids) // 2], ids[-1])}
        count = sum(len(x) for _, x in stream(folder, arm, roots, restrict=sampled))
        require(
            count == int(np.isin(index["parent"][arms[arm]], list(sampled)).sum()) and count > 0,
            "decode count",
        )
        checked[arm] = dict(parents=len(sampled), verified=count, families=len(subset))
        log("manifest_readback", arm=arm, windows=count, errors=0)
    save(folder / "readback.json", checked)
    return dict(index=sha256(folder / "release.json"), readback=checked)
