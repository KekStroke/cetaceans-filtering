"""Verified incremental rebuild of one mixed batch after deterministic exclusions."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import fingerprint as fp
from .io import log, read, reserve, rows, save, sha256, write_rows
from .spectrum import WIDTH, measure


def refresh(root, previous, spectra, out, strata, workers):
    proof, prior = read(previous/"proof.json"), read(spectra/"spectra.json")
    raw = previous/"landmarks.bin"
    if (proof["features"] != sha256(raw) or proof["index"] != sha256(previous/"index.jsonl")
            or proof["projection"] != sha256(Path(fp.__file__)) or prior["bin_hz"] != WIDTH
            or prior["spectrum"] != sha256(spectra/"spectra.jsonl")):
        raise ValueError("previous computation changed")
    index = {r["id"]:(i,r) for i,r in enumerate(rows(previous/"index.jsonl"))}
    data = {r["id"]:r for r in rows(spectra/"spectra.jsonl")}
    if (len(index) != proof["files"] or set(index) != set(data)
            or {v[1]["stratum"].replace(":", "_") for v in index.values()} != set(strata)):
        raise ValueError("wrong batch")
    points = np.memmap(raw, dtype=fp.DTYPE, mode="r")
    if len(points) != proof["rows"]:
        raise ValueError("previous landmark size")
    inputs = list(fp.candidates(root/"provisional", strata))
    if len(inputs) != len({r["id"] for r in inputs}):
        raise ValueError("repeated parent")
    out.mkdir(exist_ok=True, parents=True)
    reserve(out, raw.stat().st_size+2**30)

    def task(pair):
        i, item = pair
        slim = {k:v for k,v in item.items() if k != "starts"}
        ident = item["id"]
        if ident in index:
            num, before = index[ident]
            # A receipt includes all window starts and the role of this parent.
            if all(before[k] == value for k, value in slim.items()):
                j, n = before["first"], before["landmarks"]
                a = np.array(points[j:j+n])
                if (len(a) != n or not np.all(a["file"] == num)
                        or data[ident]["sha"] != item["file_sha"]):
                    raise ValueError("stale input")
                a["file"] = i
                return slim, a, data[ident], 1
        return slim, fp.signatures(pair), measure(item), 0

    count = reused = 0
    measured, meta = [], []
    tic = time.monotonic()
    with ThreadPoolExecutor(workers) as pool, (out/"landmarks.bin").open("xb") as h:
        for start in range(0, len(inputs), 16):
            batch = enumerate(inputs[start:start+16], start)
            for r, a, b, same in pool.map(task, batch):
                measured.append(b)
                meta.append(dict(r, first=count, landmarks=len(a)))
                count += len(a)
                reused += same
                h.write(a.tobytes())
                if time.monotonic()-tic > 55:
                    log("refresh", checked=len(meta), total=len(inputs), reused=reused)
                    tic = time.monotonic()
    if count*fp.DTYPE.itemsize != (out/"landmarks.bin").stat().st_size:
        raise IOError("truncated fingerprint output")
    source = dict(fingerprints=sha256(previous/"proof.json"), spectra=sha256(spectra/"spectra.json"),
                  reused=reused, fresh=len(inputs)-reused)
    result = dict(proof, files=len(inputs), rows=count, by_collection=dict(ssl=len(inputs)),
                  no_anchor=dict(ssl=sum(not v["landmarks"] for v in meta)),
                  index=write_rows(out/"index.jsonl", meta), features=sha256(out/"landmarks.bin"),
                  source=source)
    save(out/"proof.json", result)
    save(out/"spectra.json", dict(files=len(measured), source=source, bin_hz=WIDTH,
                                 spectrum=write_rows(out/"spectra.jsonl", measured)))
    log("refreshed", **source)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in ("root", "previous", "spectra", "out"):
        p.add_argument(f, type=Path)
    p.add_argument("--strata", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    refresh(a.root, a.previous, a.spectra, a.out, a.strata, a.workers)
