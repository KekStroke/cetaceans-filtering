"""Bounded reads of FLAC STREAMINFO before selecting hour blocks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from .collection import get, plan, stem
from .io import canonical, log, rows, save, sha256, write_rows
from .master import inventory, source


def streaminfo(buf):
    if len(buf) < 42 or buf[:4] != b"fLaC" or buf[4] & 127 or buf[5:8] != b"\0\0\x22":
        raise ValueError("expected FLAC STREAMINFO")
    bits = int.from_bytes(buf[18:26], "big")
    return dict(hz=bits >> 44, channels=((bits >> 41) & 7)+1, bits=((bits >> 36) & 31)+1,
                frames=bits & ((1 << 36)-1))


def header(s, r):
    with get(source(s, r), headers={"Range": "bytes=0-63", "Accept-Encoding": "identity"}, stream=True) as resp:
        if resp.status_code not in (200, 206):
            raise IOError("header request status")
        info = streaminfo(next(resp.iter_content(64)))
    return dict(name=r["name"], revision=r["revision"], **info)


def inspect(s, folder, workers):
    root = folder / "headers"
    root.mkdir(exist_ok=True, parents=True)
    path = root / (stem(s) + ".jsonl")
    part = path.with_suffix(".part")
    old = {r["name"]: r for r in rows(path)} if path.exists() else {}
    if part.exists():
        with part.open(encoding="utf-8") as f:
            import json
            for line in f:
                if line.endswith("\n"):
                    old.update({r["name"]: r for r in [json.loads(line)]})
    todo = [r for r in inventory(s, folder / "inventory")
            if old.get(r["name"], {}).get("revision") != r["revision"]]
    last = monotonic()
    errors = {}
    log("headers", stratum=stem(s), pending=len(todo), cached=len(old))

    def one(r):
        try:
            return header(s, r), None
        except Exception as e:
            return None, (type(e).__name__, getattr(getattr(e, "response", None), "status_code", None))

    with ThreadPoolExecutor(workers) as pool, part.open("a", encoding="utf-8") as f:
        for item, (found, error) in zip(todo, pool.map(one, todo)):
            if error:
                errors[item["name"]] = error
            else:
                old[item["name"]] = found
                f.write(canonical(found) + "\n")
            if monotonic()-last > 55:
                last = monotonic()
                f.flush()
                log("header_progress", stratum=stem(s), retained=len(old), errors=len(errors))
    digest = write_rows(path, (old[k] for k in sorted(old)))
    save(path.with_suffix(".summary"), dict(files=len(old), sha=digest, errors=errors))
    if not errors and digest == sha256(path):
        part.unlink(missing_ok=True)
    log("header_end", stratum=stem(s), retained=len(old), errors=len(errors))
    return len(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("prefix", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    data = [s for s in plan(args.plan) if s["family"].startswith(tuple(args.prefix))]
    if not data:
        raise ValueError("empty selector")
    failed = sum(inspect(s, args.root, args.workers) for s in data)
    log("end", failures=failed, strata=len(data))
    if failed:
        raise SystemExit(1)
