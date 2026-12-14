"""Quantify source timing and extended waveform support for SSL-only conflicts."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .io import read, rows, save, sha256, log
from .bandwidth import convert


def correlation(x, y):
    a, b = x-x.mean(), y-y.mean()
    return float(a@b/max(1e-20, np.linalg.norm(a)*np.linalg.norm(b)))


def region(item, pos):
    with sf.SoundFile(item["path"]) as f:
        left = max(pos-32000, 0)
        f.seek(left*4)
        x = f.read(8*32000, dtype="float32")
    return x, pos-left


def detail(left, right, candidate):
    a, b = candidate["offset"]
    lag = candidate["lag"]
    x, i = region(left, a)
    y, j = region(right, b)
    x, y = x.astype("float64"), y.astype("float64")
    # 8 phases at 8 kHz correspond to 2 phases at 32 kHz.
    up = resample_poly(y, 2, 1)
    shifted = round(8*lag)
    result = []
    for low, high in [(-.245, .245), (-2.5, 2.5), (-2.5, -.25), (.25, 2.5)]:
        start = max(-4*i, -4*j+20+max(0,(-shifted+1)//2), round(low*32000))
        stop = min(len(x)-4*i, len(y)-4*j-20-max(0,(shifted+1)//2), round(high*32000))
        if stop-start < 1000:
            continue
        one = x[4*i+start:4*i+stop]
        two = up[(4*j+start)*2+shifted:(4*j+stop)*2+shifted:2]
        if len(one) != len(two):
            raise ValueError("alignment")
        # Adjacent windows and first differences distinguish identical
        # background from a common impulse or near-monochromatic sound.
        x8, y8 = (convert(z.astype(np.float32), 32000, 8000).astype("float64") for z in (one, two))
        result.append(dict(interval=[low, high], n=len(one), rho32=correlation(one, two),
                           rho8=correlation(x8, y8), diff=correlation(np.diff(one), np.diff(two)),
                           diff8=correlation(np.diff(x8), np.diff(y8))))
    return result


def inspect(folder, output):
    report = read(folder/"audit.json")
    if report["pairs"] != sha256(folder/"candidates.jsonl"):
        raise ValueError("changed candidate list")
    needed = set(report["review_required"])
    index = {r["id"]:r for f in report["sources"] for r in rows(Path(f)/"index.jsonl")
             if r["collection"] == "ssl" and r["id"] in needed}
    meta = {}
    for ident, item in index.items():
        rec = read(Path(item["path"]).with_suffix(".json"))
        if rec["source_sha256"] != item["source_sha"] or sha256(Path(item["path"])) != item["file_sha"]:
            raise ValueError("changed source")
        meta[ident] = {k:item[k] for k in ["role", "group", "stratum", "source", "offset"]}
        meta[ident].update({k:rec[k] for k in ["utc", "node", "source_uri", "source_header_hz", "channel"]})
    evidence = []
    for can in rows(folder/"candidates.jsonl"):
        if not can["hold"]:
            continue
        details = None
        if all(c == "ssl" for c in can["collection"]) and "lag" in can:
            details = detail(index[can["left"]], index[can["right"]], can)
        evidence.append(dict(candidate=can, details=details))
    save(output/"extended.json", dict(index=meta, pairs=evidence, audit=sha256(folder/"audit.json")))
    log("checked", pairs=len(evidence), parents=len(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inspect(args.folder, args.output)
