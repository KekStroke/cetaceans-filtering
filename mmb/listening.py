"""Create two offline, pseudonymised listening workspaces with private join keys."""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .io import canonical, key, log, rows, save, sha256, write_rows
from .listener_guide import coordinator, instructions

FIELDS = dict(clicks=["direct_pulse_sample", "uncertain"],
              ssl=["impulses", "tonal_calls", "vessel", "other_background", "uncertain"])
SIZES = dict(clicks=200, ssl=250)


def packet_order(root, task, reader):
    click = task == "clicks"
    field = "sample_id" if click else "id"
    name = f"reader{'AB'.index(reader)+1}.jsonl" if click else "template.jsonl"
    fields = FIELDS[task]
    aliases = []
    for r in rows(root/name):
        if set(r) != {field, *fields} or any(r[f] is not None for f in fields):
            raise ValueError("expected a blank template")
        if not re.fullmatch("[0-9a-f]{64}" if click else "[0-9a-f]{18}", r[field]):
            raise ValueError("unexpected input id")
        aliases.append(r[field])
    if len(aliases) != SIZES[task] or len(set(aliases)) != len(aliases):
        raise ValueError("incomplete or repeated inputs")
    return aliases if click else sorted(aliases, key=lambda x: key("MMB21", reader, x))


def prepare(root, task, reader, aliases):
    items, links = [], []
    for alias in aliases:
        path = root/(alias+".wav")
        if path.is_symlink() or path.resolve().parent != root.resolve():
            raise ValueError("unexpected link in reader inputs")
        signal, rate = sf.read(path, dtype="float32")
        seconds = .16 if task == "clicks" else 2.5
        if (signal.ndim != 1 or len(signal) != round(seconds*rate) or
                not np.all(np.isfinite(signal)) or (task == "ssl" and rate != 32000)):
            raise ValueError("invalid blind audio")
        raw = signal.astype("<f4", copy=False).tobytes()
        # Never embed original names or RIFF metadata. Sample zero is the start of this excerpt.
        item = dict(id=key("reader-v1", task, reader, alias)[:24], rate=rate, n=len(signal))
        links.append(dict(**item, alias=alias, wav=sha256(path)))
        items.append(dict(**item, pcm=base64.b64encode(raw).decode("ascii")))
    packet = key("offline-v1", task, reader, canonical(links))[:24]
    return (dict(packet=packet, reader=reader, task=task, fields=FIELDS[task],
                 items=items, help=instructions(task, reader)),
            [dict(packet=packet, reader=reader, **r) for r in links])


def render(template, payload):
    if template.count("__PACKET__") != 1:
        raise ValueError("invalid page template")
    return template.replace("__PACKET__", canonical(payload).replace("<", r"\u003c")).encode("utf-8")


def archive(dest, template, payload, links):
    base = payload["task"]+"_"+payload["reader"]
    page = render(template, payload)
    guide = payload["help"].encode("utf-8")
    files = {"START.html": page, base+".md": guide}
    path = dest/(base+".zip")
    with zipfile.ZipFile(path, "x") as z:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o100600 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)
    (dest/(base+".md")).write_bytes(guide)
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(files) or any(z.read(k) != v for k, v in files.items()):
            raise IOError("archive readback mismatch")
    # Independent parse and binary length check after HTML escaping.
    start = b'<script id="packet" type="application/json">'
    check = json.loads(page.split(start, 1)[1].split(b"</script>", 1)[0])
    if check != payload:
        raise ValueError("embedded packet mismatch")
    for item, link in zip(check["items"], links, strict=True):
        if (set(item) != {"id", "rate", "n", "pcm"} or
                len(base64.b64decode(item["pcm"], validate=True)) != 4*link["n"] or
                item["id"] != link["id"]):
            raise ValueError("unexpected embedded fields or length")
    log("archive", file=path.name, bytes=path.stat().st_size, items=len(links))


def build(root, task, dest, private):
    if dest.exists() or private.resolve().is_relative_to(dest.resolve()):
        raise ValueError("new handoff directory and separate private directory required")
    order = {reader: packet_order(root, task, reader) for reader in "AB"}
    a, b = order.values()
    if a == b or set(a) != set(b):
        raise ValueError("expected the same recordings in two different orders")
    if shutil.disk_usage(dest.parent).free < 750*2**20:
        raise OSError("insufficient room for distribution")
    tmp = dest.with_name(dest.name+".building")
    tmp.mkdir(mode=0o700)
    template = Path(__file__).with_name("listener.html").read_text(encoding="utf-8")
    receipt = dict(task=task, count=len(a), displaced=sum(x != y for x, y in zip(a, b)), readers={})
    for reader in "AB":
        payload, links = prepare(root, task, reader, order[reader])
        archive(tmp, template, payload, links)
        receipt["readers"][reader] = write_rows(private/f"join_{reader}.jsonl", links)
        if reader == "A":
            first = {r["alias"]: r["wav"] for r in links}
        elif first != {r["alias"]: r["wav"] for r in links}:
            raise ValueError("audio changed between readers")
        del payload
    (tmp/"README.md").write_bytes(coordinator(task).encode("utf-8"))
    receipt["sha256"] = {p.name: sha256(p) for p in sorted(tmp.iterdir())}
    (tmp/"SHA256SUMS.txt").write_bytes("".join(
        f"{digest}  {name}\n" for name, digest in receipt["sha256"].items()).encode("utf-8"))
    save(private/"handoff.json", receipt)
    os.rename(tmp, dest)
    log("ready", **receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=FIELDS)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    build(args.root, args.task, args.dest, args.private)
