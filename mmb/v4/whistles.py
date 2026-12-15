"""Stream one official OpenWhistle shard at a time. Keep audio and the minimal role index."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow
import pyarrow.parquet as pq
import requests
import soundfile as sf

from mmb.io import key, log, read, reserve, rows, save, sha256, write_rows

LOCK = Path(__file__).with_name("openwhistle.json")
SETS = read(LOCK)
LABELS = {
    "balanced": "NSW_1 SW_Luna SW_Nana SW_Neo SW_Nikita SW_Yosefa".split(),
    "unbalanced": "NSW_3 NSW_2 NSW_1 SW_Dana SW_Luna SW_Nana SW_Neo SW_Nikita SW_Shy SW_Yosefa".split(),
    "binary": ["noise", "whistle"],
}
N = {"balanced": [2100, 450, 450], "unbalanced": [5848, 1253, 1253], "binary": [3920, 840, 840]}
ROLES = ("train", "validation", "test")
SESSIONS = {"balanced": [161, 54, 37], "unbalanced": [145, 54, 62]}


def obtain(cfg, spec):
    if cfg["name"] not in (
        "dolphinteam/OpenWhistle-Detection-Finetuning",
        "dolphinteam/OpenWhistle-Classification-Finetuning",
    ):
        raise ValueError("origin")
    url = (
        "https://huggingface.co/datasets/"
        + cfg["name"]
        + "/resolve/"
        + cfg["revision"]
        + "/"
        + quote(spec["path"])
    )
    tmp = Path(os.environ["TMPDIR"]) / "page.download"
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(25, 120)) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as h:
                    for part in resp.iter_content(1024 * 1024):
                        h.write(part)
                        if h.tell() > spec["bytes"]:
                            raise ValueError("size")
            if tmp.stat().st_size != spec["bytes"]:
                raise IOError("truncated")
            if "sha256" in spec:
                if sha256(tmp) != spec["sha256"]:
                    raise ValueError("LFS mismatch")
            else:
                h = hashlib.sha1(
                    ("blob " + str(spec["bytes"]) + chr(0)).encode() + tmp.read_bytes()
                )
                if h.hexdigest() != spec["git"]:
                    raise ValueError("artifact mismatch")
            return tmp
        except (requests.RequestException, OSError) as e:
            log("retry", attempt=attempt, part=spec["path"], error=type(e).__name__)
            if attempt == 3:
                raise IOError("public shard unavailable") from None
            time.sleep(2**attempt)


def decode(row, task, split, aux):
    name = row["name"]
    if task == "binary":
        source = aux[name]
        multi = [int(v) for v in row["label"]]
        label = int(any(multi))
        if (
            multi != json.loads(source["label_tensor"])
            or len(multi) != 7
            or not set(multi) <= {0, 1}
            or label != int(source["label_id"])
            or str(row["binary_label"]) not in (str(label), LABELS[task][label])
            or source["split"] != split
        ):
            raise ValueError("whistle detection target")
        session = source["session_id"]
        extra = dict(types=multi)
    else:
        label = int(row["label"])
        session = Path(name).stem
        extra = dict(onset=row["onset"], offset=row["offset"], event=row["whistle_name"])
        if not 0 <= label < len(LABELS[task]) or row["onset"] >= row["offset"]:
            raise ValueError("whistle taxonomy")
    blob = row["audio"]["bytes"]
    samples, hz = sf.read(io.BytesIO(blob), dtype="float32")
    if (
        samples.ndim != 1
        or not len(samples)
        or not np.isfinite(samples).all()
        or hz not in (44100, 96000)
        or (task == "binary" and len(samples) != hz // 2)
    ):
        raise ValueError(f"unexpected waveform {samples.shape}, {hz}")
    if not session:
        raise ValueError("missing session")
    cut = samples[: 3 * hz].astype("<f4")
    identifier = key(
        task, split, name, extra.get("onset"), extra.get("offset"), hashlib.sha256(blob).hexdigest()
    )
    item = dict(
        id=identifier,
        task=task,
        source=name,
        role=split,
        session=session,
        label=label,
        rate=hz,
        n=len(cut),
        frames=len(samples),
        pcm=hashlib.sha256(cut).hexdigest(),
        silent=not np.any(cut),
        **extra,
    )
    return item, cut


def collect(out):
    aux = {}
    total = []
    log(
        "source_versions",
        sha=sha256(LOCK),
        pyarrow=pyarrow.__version__,
        soundfile=sf.__version__,
        free=reserve(out, 4 * 2**30),
    )
    first = time.monotonic()
    for cfg in (SETS["detection"], SETS["classification"]):
        for spec in sorted(cfg["parts"], key=lambda q: q["path"]):
            path = spec["path"]
            if path.endswith(".csv"):
                with obtain(cfg, spec).open(encoding="utf-8-sig") as f:
                    aux = {r["name"]: r for r in csv.DictReader(f)}
                if len(aux) != 5600:
                    raise ValueError("detection split manifest")
                continue
            if path.endswith(".json"):
                summary = read(obtain(cfg, spec))
                if summary["rows_total"] != len(aux):
                    raise ValueError("detection metadata")
                continue
            task = path.split("/")[0]
            if task == "data":
                task = "binary"
            role = Path(path).stem.split("-")[0]
            stem = task + "-" + Path(path).stem
            done = out / (stem + ".json")
            chunk = out / (stem + ".f32")
            index = out / (stem + ".jsonl")
            if done.is_file():
                check = read(done)
                if (
                    check["input"] != spec["sha256"]
                    or check["audio"] != sha256(chunk)
                    or check["index"] != sha256(index)
                    or check["code"] != sha256(Path(__file__))
                ):
                    raise ValueError("different release already staged")
                total.extend(rows(index))
                continue
            inp = obtain(cfg, spec)
            fragment = []
            data = pq.ParquetFile(inp)
            columns = ["name", "label", "audio"] + (
                ["binary_label"] if task == "binary" else ["onset", "offset", "whistle_name"]
            )
            with chunk.open("xb") as pcm:
                for batch in data.iter_batches(batch_size=32, columns=columns, use_threads=False):
                    for row in batch.to_pylist():
                        item, x = decode(row, task, role, aux)
                        fragment.append(dict(item, file=chunk.name, start=pcm.tell() // 4))
                        pcm.write(x)
            del data
            save(
                done,
                dict(
                    code=sha256(Path(__file__)),
                    audio=sha256(chunk),
                    index=write_rows(index, fragment),
                    input=spec["sha256"],
                    file=chunk.name,
                    n=len(fragment),
                ),
            )
            total.extend(fragment)
            log(
                "whistles",
                task=task,
                part=stem,
                n=len(fragment),
                total=len(total),
                errors=0,
                seconds=time.monotonic() - first,
            )
    return total


def audit(all_rows):
    sessions = {}
    summary = {}
    for task, labels in LABELS.items():
        data = [r for r in all_rows if r["task"] == task]
        if [sum(r["role"] == k for r in data) for k in ROLES] != N[task]:
            raise ValueError("unexpected coverage")
        if len({r["id"] for r in data}) != len(data):
            raise ValueError("nonunique IDs")
        seen = set()
        known = set()
        check = {}
        sessions[task] = {r["session"] for r in data}
        for i in (2, 1, 0):
            role = ROLES[i]
            view = [r for r in data if r["role"] == role]
            groups = {r["session"] for r in view}
            pcm = {r["pcm"] for r in view}
            if task in SESSIONS and len(groups) != SESSIONS[task][i]:
                raise ValueError(f"{task} {role} sessions {len(groups)}")
            for r in view:
                r["use"] = r["session"] not in seen and r["pcm"] not in known
            included = [r for r in view if r["use"]]
            freq = Counter(r["label"] for r in included)
            if set(freq) != set(range(len(labels))):
                raise ValueError("unsupported label")
            check[role] = dict(
                rows=len(view),
                sessions=len(groups),
                classes=freq,
                cross_sessions=len(groups & seen),
                cross_pcm=len(pcm & known),
                within=len(view) - len(pcm),
                kept=len(included),
                silent=sum(r["silent"] for r in view),
                min_frames=min(r["frames"] for r in view),
                max_frames=max(r["frames"] for r in view),
            )
            seen.update(groups)
            known.update(pcm)
        summary[task] = check
    cross = {
        k + "/" + j: len(sessions[k] & sessions[j]) for k in sessions for j in sessions if k < j
    }
    return summary, cross


def main():
    out = Path(os.environ["MMB_OUT"])
    target = Path(os.environ["MMB_Y"]) / "datasets/marine-mammal-bench" / os.environ["MMB_JOB"]
    target.mkdir(exist_ok=True)
    data = collect(target)
    summary, cross = audit(data)
    table = write_rows(target / "roles.jsonl", data)
    parts = [read(f) for f in sorted(target.glob("*.json")) if f.name != "receipt.json"]
    files = {r["file"]: r["audio"] for r in parts}
    if sum(r["n"] for r in parts) != len(data) or not files:
        raise ValueError("shard manifest")
    receipt = dict(
        rows=len(data),
        files=files,
        index=table,
        versions=SETS,
        classes=LABELS,
        tasks=summary,
        common_sessions=cross,
        rates={t: Counter(r["rate"] for r in data if r["task"] == t) for t in N},
        seconds=sum(r["n"] / r["rate"] for r in data),
        bytes=sum((target / n).stat().st_size for n in files),
        code=sha256(Path(__file__)),
    )
    save(target / "receipt.json", receipt)
    save(out / "checked.json", receipt)
    log("whistles_checked", rows=len(data), bytes=receipt["bytes"], sessions=cross, errors=0)


if __name__ == "__main__":
    main()
