"""Bounded read-ahead for deployments with long runs of clipping.

A partial read can reject a source, never admit one. The predicate uses the
same float32 FIR as master.encode and discards the entire right edge.
"""
from __future__ import annotations

import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from .bandwidth import convert
from .collection import get
from .io import log
from .master import RATE, source

PREFIX = 96 * 1024
FRAMES = 8192


def evidence(raw, channel, frames=FRAMES):
    with sf.SoundFile(io.BytesIO(raw)) as f:
        if f.samplerate != 48000 or f.subtype != "PCM_24" or f.channels <= channel or f.format != "FLAC":
            return None
        buf = np.empty((frames, f.channels), dtype=np.float32)
        n = sf._snd.sf_readf_float(f._file, sf._ffi.cast("float *", buf.ctypes.data), frames)
        if n != frames or sf._snd.sf_error(f._file) or not np.isfinite(buf).all():
            return None
    edge = convert(buf[:, channel], 48000, RATE)[:-512]
    values = np.rint(edge * 8388608)
    bad = np.flatnonzero((values < -8388608) | (values >= 8388608))
    if len(bad):
        first = int(bad[0])
        return f"prefix overload: sample={first}, value={int(values[first])}, sha256={hashlib.sha256(raw).hexdigest()}"
    return None


def partial(s, row):
    if s["family"] != "Orcasound" or row["bytes"] < PREFIX:
        return None
    tag = row["revision"]
    headers = {"If-Match": '"'+tag+'"', "Accept-Encoding": "identity"}
    # Keep a single conditional request. Close it as soon as one fully
    # supported output sample proves that the 24-bit master would overload.
    with get(source(s, row), headers=headers, stream=True) as r:
        if (r.status_code != 200 or int(r.headers.get("Content-Length", 0)) != row["bytes"]
                or r.headers.get("ETag", "").strip('"') != tag):
            return None
        buffer = bytearray()
        for n, chunk in enumerate(r.iter_content(PREFIX), start=1):
            buffer.extend(chunk)
            if n not in (1, 4, 12, 28) and len(buffer) != row["bytes"]:
                continue
            count = (FRAMES if n == 1 else (n*PREFIX-32768)//6)
            if len(buffer) == row["bytes"]:
                count = 48000*29
            reason = evidence(buffer, int(s["source_channel_0based"]), count)
            if reason:
                return reason + f", bytes={len(buffer)}"
    return None


def lookahead(s, pools, failed, checked, workers, depth=24, progress=None):
    """Only inspect the next few positions for the affected date and quarter."""
    todo = {}
    for entries in pools.values():
        if any(p in failed for _, p, *_ in entries):
            queue = sorted(entries, key=lambda z: z[:3])
            first = next(i for i, row in enumerate(queue) if row[1] in failed)
            for _, p, _, _, row in queue[first+1:first+1+depth]:
                if p not in checked and p not in failed:
                    todo[p] = row

    def examine(p):
        try:
            return p, partial(s, todo[p]), 0
        except Exception:
            # Errors revert to the normal, fully verified retrieval path.
            return p, None, 1

    if not todo:
        return {}
    errors, found, tic = 0, {}, time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for i, (p, reason, error) in enumerate(pool.map(examine, todo)):
            errors += error
            if reason:
                found[p] = reason
            if time.monotonic() - tic >= 55:
                if progress is not None:
                    progress(found)
                log("prefix", total=len(todo), done=i+1, errors=errors, excluded=len(found))
                tic = time.monotonic()
    checked.update(todo)
    log("lookahead", checked=len(todo), errors=errors, excluded=len(found), workers=workers)
    return found
