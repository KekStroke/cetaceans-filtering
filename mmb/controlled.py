"""One physical timeline per labelled parent for the controlled bandwidth study."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .bandwidth import band_view, convert
from .io import key, log, read, reserve, rows, save, sha256, write_rows

RATES = (8000, 16000, 32000)


def valid_bits(subtype):
    return {"PCM_U8": 8, "PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}.get(subtype)


def source(row):
    return row["parent"] if row.get("archive") == "W" else row


def encode(r):
    data = Path(r["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != r["sha256"]:
        raise ValueError("source file changed")
    x, fs = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(x[:, r["channel"]], dtype="<f4")
    if (fs != r["rate"] or len(mono) != r["frames"] or not np.isfinite(mono).all()
            or hashlib.sha256(mono).hexdigest() != r["pcm_f32"]):
        raise ValueError("source identity")
    hz = min(32000, fs)
    gain = 1.
    if hz == fs:
        # The supplied HICEAS WAV, including its original sampling clock.
        blob = data
        channel = r["channel"]
        samples = len(mono)
        fmt = "native"
        digest = r["pcm_f32"]
        rep = "float32le"
    else:
        y = convert(mono, fs, hz)
        if abs(len(y) - len(mono)*hz/fs) >= 1 or not np.isfinite(y).all():
            raise ValueError("resampling")
        # A single shared attenuation for an entire parent if the FIR overshoots.
        # No clipping and no separate normalization for the three conditions.
        peak = float(np.max(np.abs(y)))
        if peak > 1-2**-23:
            gain = (1-2**-23)/peak
        q = np.rint(y.astype(np.float64)*(gain*8388608.))
        if np.any((q < -8388608) | (q > 8388607)):
            raise ValueError("unsafe quantization")
        codes = q.astype("<i4") << 8
        f = io.BytesIO()
        sf.write(f, codes, hz, format="FLAC", subtype="PCM_24")
        blob = f.getvalue()
        decoded, decoded_hz = sf.read(io.BytesIO(blob), dtype="int32")
        if decoded_hz != hz or not np.array_equal(decoded, codes):
            raise ValueError("FLAC roundtrip")
        channel, samples, fmt = 0, len(y), "FLAC/PCM_24"
        digest = hashlib.sha256(codes).hexdigest()
        rep = "int32le_left"
    return blob, dict(channel=channel, master_frames=samples, master_hz=hz, format=fmt,
                      master_sha256=hashlib.sha256(blob).hexdigest(), pcm_sha256=digest,
                      pcm=rep, gain=gain, source_hz=fs, source_bits=valid_bits(r["encoding"]))


def plans(records, outer, eligibility, rate):
    """Keep the already assigned tape folds. Require training support in each outer fold."""
    eligible = {r["id"] for r in records if rate in eligibility[r["id"]]}
    labels = {r["id"]: r["label"] for r in records}
    tapes = {r["id"]: r["linked"] for r in records}
    folds = dict(zip(outer["ids"], outer["outer"]))
    if set(folds) != set(labels):
        raise ValueError("unrecognized species split")
    removed = {}
    classes = sorted(set(labels.values()))
    for label in classes:
        ids = [i for i in eligible if labels[i] == label]
        if not ids:
            removed[label] = "no eligible clips"
        elif len({folds[i] for i in ids}) < 2:
            removed[label] = "absent from an outer training fold"
    mask = [i in eligible and labels[i] not in removed for i in outer["ids"]]
    ids = [i for i, keep in zip(outer["ids"], mask) if keep]
    if not ids:
        raise ValueError("no supported species")
    result = {k: outer[k] for k in ("seed", "grouping")}
    result.update(ids=ids, outer=[folds[i] for i in ids], inner=[], rate=rate,
                  excluded=removed, clips=len(ids), tapes=len({tapes[i] for i in ids}),
                  classes=sorted(set(classes)-set(removed)))
    for count, inner in enumerate(outer["inner"]):
        assignment = [t for keep, t in zip(mask, inner["fold"]) if keep]
        missing = []
        for j in range(3):
            learn = {labels[i] for i, k in zip(ids, assignment) if k not in (-1, j)}
            missing.append(sorted(set(result["classes"])-learn))
            if (j not in assignment or len(learn) < 2
                    or any((k == -1) != (folds[i] == count) for i, k in zip(ids, assignment))):
                raise ValueError("invalid inner fold")
        result["inner"].append(dict(seed=inner["seed"], fold=assignment, missing=missing))
    return result


def pack(folder, spectral, out, workers, private):
    tasks = ("field", "clips") if private else ("hiceas", "species", "clicks")
    summary = read(folder/"roles.json")
    meta = read(spectral/"spectra.json")
    if sha256(spectral/"spectra.jsonl") != meta["spectrum"]:
        raise ValueError("spectral inventory")
    checks = {r["id"]: r for r in rows(spectral/"spectra.jsonl")}
    queue, inputs, metadata, support = {}, [], [], {}
    for task in tasks:
        f = folder/(task+".jsonl")
        if sha256(f) != summary[task]:
            raise ValueError("role identity " + task)
        for r in rows(f):
            p = source(r)
            ident = r["id"]
            pid = key("labelled", p["sha256"], p["channel"])
            if ident in support:
                raise ValueError("repeated input")
            stats = checks[key("parent", ident) if r.get("archive") == "W" else ident]
            if p["sha256"] != stats["sha"] or p["channel"] != stats["channel"]:
                raise ValueError("changed channel or source")
            nominal = min(p["rate"], 32000)
            eligible = [k for k in RATES if nominal >= k]
            support[ident] = eligible
            if eligible:
                queue.setdefault(pid, p)
            available = dict(id=ident, parent_id=pid, task=task, digital_rates=eligible)
            if task == "field":
                available["prompts"] = [[a["start"], a["end"]] for a in r["events"]]
            if task == "hiceas":
                available["interim"] = r["role"] != "test"
            inputs.append(available)
            # No nominal frequency inferred from a quiet event. These downstream
            # collections support file-level manipulations. Calibration is separate.
            edges = {str(k): stats["upper_db"][k//1000-2] for k in eligible}
            metadata.append(dict(id=ident, parent_id=pid, task=task, source_sha256=p["sha256"],
                                 source_header_hz=p["rate"], source_channel=p["channel"],
                                 source_valid_bits=valid_bits(p["encoding"]), source_ceiling_hz=None,
                                 bandwidth_evidence=edges, passband_hz=None,
                                 clipped=stats["clipped_input"], digital_rates=eligible,
                                 eligible_max_hz=16000 if task == "hiceas" else None,
                                 scope="BEANS supplied clock" if task=="hiceas" else "delivered digital recording",
                                 exclusion_reason=None if task=="hiceas" else "unverified sensor chain"))
    hashes = {}
    out.mkdir(exist_ok=True, parents=True)
    reserve(out, 12*2**30)
    if not private:
        if sha256(folder/"species_linked.json") != summary["species_linked"]:
            raise ValueError("species split changed")
        outer = read(folder/"species_linked.json")
        for hz in RATES:
            plan = plans(list(rows(folder/"species.jsonl")), outer, support, hz)
            f = out/f"species_{hz}.json"
            save(f, plan)
            hashes[f.name] = sha256(f)
            if hz == 16000:
                dev = {i for i, k in zip(plan["ids"], plan["outer"]) if k != 0}
                for r in inputs:
                    if r["task"] == "species":
                        r["interim"] = r["id"] in dev
    unique = list(queue)
    masters = []
    now = time.monotonic()
    path = out/"masters.bin"
    with path.with_suffix(".part").open("wb") as dst, ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(unique), workers*2):
            batch = unique[start:start + workers*2]
            for p, (blob, info) in zip(batch, pool.map(encode, (queue[i] for i in batch))):
                masters.append(dict(parent_id=p, offset=dst.tell(), size=len(blob), **info))
                dst.write(blob)
                if time.monotonic()-now > 55:
                    log("band_pack", done=len(masters), total=len(unique), bytes=dst.tell())
                    now = time.monotonic()
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(path.with_suffix(".part"), path)
    hashes["masters.bin"] = sha256(path)
    hashes["masters.jsonl"] = write_rows(out/"masters.jsonl", masters)
    hashes["views.jsonl"] = write_rows(out/"views.jsonl", inputs)
    hashes["evidence.jsonl"] = write_rows(out/"evidence.jsonl", metadata)
    report = dict(hashes=hashes, tasks=tasks, counts=Counter(r["task"] for r in inputs), parents=len(masters),
                  attenuated=sum(m["gain"] < 1 for m in masters), bytes=path.stat().st_size,
                  shared=len(inputs)-len(masters)-sum(not r["digital_rates"] for r in inputs),
                  roles=sha256(folder/"roles.json"), spectra=meta["spectrum"], internal_only=bool(private))
    save(out/"pack.json", report)
    log("controlled", parents=report["parents"], bytes=report["bytes"], counts=report["counts"])


class Reader:
    def __init__(self, root, verify=True):
        self.path = root/"masters.bin"
        self.report = read(root/"pack.json")
        files = ("views.jsonl", "masters.jsonl") + (("masters.bin",) if verify else ())
        for file in files:
            if sha256(root/file) != self.report["hashes"][file]:
                raise IOError("changed master pack " + file)
        self.items = {r["id"]: r for r in rows(root/"views.jsonl")}
        self.index = {r["parent_id"]: r for r in rows(root/"masters.jsonl")}

    def master(self, ident):
        m = self.index[self.items[ident]["parent_id"]]
        with self.path.open("rb") as h:
            h.seek(m["offset"])
            blob = h.read(m["size"])
        if hashlib.sha256(blob).hexdigest() != m["master_sha256"]:
            raise IOError("block digest")
        x, hz = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        if hz != m["master_hz"] or len(x) != m["master_frames"]:
            raise ValueError("parent clock")
        return np.ascontiguousarray(x[:, m["channel"]]), hz

    def signal(self, ident, rate):
        if rate not in self.items[ident]["digital_rates"]:
            raise ValueError("ineligible physical rate")
        x, fs = self.master(ident)
        return band_view(x, fs, rate, fs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("spectral", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    pack(a.folder, a.spectral, a.out, a.workers, a.private)
