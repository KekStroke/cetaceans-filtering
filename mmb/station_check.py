"""Independent checks of physical channels and clipping on deterministic raw prefixes."""
import argparse
import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .bandwidth import convert
from .collection import get, plan
from .io import key, log, save, write_rows
from .master import inventory, source


def check(item):
    s, row = item
    size = min(384*1024, row["bytes"])
    tag = row["revision"]
    info = dict(stratum=s["stratum"], utc=row["utc"], channel=int(s["source_channel_0based"]),
                source=source(s, row), revision=tag, bytes=size)
    tic = time.monotonic()
    try:
        headers = {"If-Match": '"'+tag+'"', "Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"}
        with get(info["source"], headers=headers, stream=True) as stream:
            if stream.status_code != 206 or stream.headers["ETag"].strip('"') != tag:
                raise IOError("revision")
            data = stream.content
            if len(data) != size:
                raise IOError("length")
        with sf.SoundFile(io.BytesIO(data)) as f:
            if f.samplerate != 48000 or f.format != "FLAC" or f.subtype != "PCM_24":
                raise IOError("format")
            x = np.empty((48000, f.channels), np.float32)
            n = sf._snd.sf_readf_float(f._file, sf._ffi.cast("float *", x.ctypes.data), len(x))
            if n != len(x) or sf._snd.sf_error(f._file):
                raise IOError("short")
        y = convert(x[:, info["channel"]], 48000, 32000)[:-512]
        q = np.rint(y * 8388608)
        src = np.rint(x * 8388608)
        info.update(seconds=time.monotonic()-tic, sha=hashlib.sha256(data).hexdigest(),
                    overload=int(((q < -8388608) | (q >= 8388608)).sum()),
                    rails=((src <= -8388608) | (src >= 8388607)).sum(0).tolist(),
                    near_limit=(np.abs(x) > .995).sum(0).tolist(),
                    rms=np.sqrt((x.astype("float64")**2).mean(0)).tolist())
    except Exception as exc:
        info["error"] = type(exc).__name__
    return info


def run(specs, root, out, readers):
    items = []
    for s in specs:
        if s["family"] != "Orcasound":
            continue
        detailed = s["stratum"] in ("rpi_port_townsend:Q4", "rpi_port_townsend:Q3")
        selected = {}
        for r in inventory(s, root/"inventory"):
            d = r["utc"][:10]
            unit = d if detailed else d[:7]
            rank = key("MMB21", "hardware", r["name"])
            if unit not in selected or selected[unit][0] > rank:
                selected[unit] = rank, r
        items.extend((s, r) for _, r in selected.values())
        log("scheduled", stratum=s["stratum"], days=len(selected))
    last = time.monotonic()
    results = []
    with ThreadPoolExecutor(readers) as pool:
        for row in pool.map(check, items):
            results.append(row)
            if time.monotonic()-last > 55:
                log("checked", done=len(results), total=len(items))
                last = time.monotonic()
    digest = write_rows(out/"station.jsonl", results)
    stats = dict(count=len(items), sha=digest, errors=sum("error" in r for r in results))
    save(out/"statistics.json", stats)
    log("inspected", **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--readers", type=int, default=4)
    args = parser.parse_args()
    run(plan(args.plan), args.root, args.out, args.readers)
