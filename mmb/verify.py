"""Exact hashes, transcode-resistant candidates and waveform verification."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
from scipy.signal import correlate

from .bandwidth import convert
from .fingerprint import DTYPE, RATE, landmarks
from .io import log, read, rows, save, sha256, write_rows

POPCNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.uint8)
LIMIT = 24
PROBES = 6


def distances(a, b):
    values = np.ascontiguousarray(a ^ b).view(np.uint8).reshape(len(a), -1)
    return POPCNT[values].sum(1)


def eligible(a, b):
    if "ssl" in (a, b):
        return True
    if a == b:
        return a in ("hiceas", "clicks", "field")
    if "clips" in (a, b):
        return "field" in (a, b)
    return "W_archive" in (a, b) or "clicks" in (a, b)


def find_candidates(index, signatures, verbose=True, ssl_only=False):
    """Search binary ranks and real projections, then check 192-bit distances."""
    # Deliberately ignore very frequent hash buckets. Silence and stationary
    # noise are separately checked by file/PCM identity and exposure calendars.
    scope = sorted({v["collection"] for v in index})
    code = np.asarray([scope.index(v["collection"]) for v in index], dtype=np.int16)
    matrix = np.array([[("ssl" in (a, b) if ssl_only else eligible(a, b))
                        for b in scope] for a in scope], dtype=bool)
    hits = {}
    last = time.monotonic()
    diagnostics = []
    for step in range(2*PROBES):
        dim = step % PROBES
        field = "code" if step < PROBES else "amplitude"
        tags = signatures[field][:, dim]
        if field == "amplitude":
            tags = tags & ((1 << 26)-1)
        order = np.argsort(tags, kind="stable")
        values = tags[order]
        changed = np.r_[True, values[1:] != values[:-1], True]
        bounds = np.flatnonzero(changed)
        sizes = np.diff(bounds)
        groups = np.flatnonzero((sizes >= 2) & (sizes <= LIMIT))
        diagnostics.append(dict(skipped_landmarks=int(sizes[sizes > LIMIT].sum()),
                                buckets=len(groups), field=field, dim=dim))
        # Each unordered pair in the same bucket, including nonadjacent rows.
        for gap in range(1, LIMIT):
            groups = groups[sizes[groups] > gap]
            if not len(groups):
                break
            for k in range(0, len(groups), 100000):
                batch = groups[k:k+100000]
                count = sizes[batch]-gap
                q = np.repeat(bounds[batch]-np.cumsum(count)+count, count)+np.arange(count.sum())
                u, v = order[q], order[q+gap]
                a, b = signatures["file"][u], signatures["file"][v]
                keep = (a != b) & matrix[code[a], code[b]]
                u, v = u[keep], v[keep]
                if not len(u):
                    continue
                delta = distances(signatures["code"][u], signatures["code"][v])
                accept = delta <= 20
                if field == "amplitude":
                    close = np.flatnonzero((delta > 20) & (delta <= 58))
                    if len(close):
                        delta_amp = distances(signatures[field][u[close]], signatures[field][v[close]])
                        accept[close] = delta_amp <= 30
                for i in np.flatnonzero(accept):
                    x, y = signatures[u[i]], signatures[v[i]]
                    pair = int(x["file"]), int(y["file"])
                    if pair[0] > pair[1]:
                        x, y = y, x
                        pair = pair[::-1]
                    point = int(delta[i]), int(x["at"]), int(y["at"])
                    options = hits.setdefault(pair, [])
                    if point not in options:
                        options.append(point)
                        options.sort(key=lambda p: (p[0], min(p[1:]) < RATE//4, -min(p[1:]), p[1:]))
                        del options[4:]
            if time.monotonic()-last > 55:
                log("bucket_progress", dim=dim, gap=gap, hits=len(hits))
                last = time.monotonic()
        if verbose:
            log("buckets", dim=dim, candidates=len(hits), ignored=diagnostics[-1]["skipped_landmarks"])
        del values, order, changed, bounds, sizes
    return hits, diagnostics


@lru_cache(maxsize=512)
def _snippet(path, fs, channel, first):
    with sf.SoundFile(path) as src:
        if src.samplerate != fs or src.channels <= channel:
            raise ValueError("changed input")
        src.seek(first*fs)
        x = src.read(5*fs, dtype="float32", always_2d=True)
    return convert(x[:, channel], fs, RATE)


def snippet(item, at):
    first = max(0, at//RATE-2)
    return _snippet(item["path"], item["rate"], item["channel"], first), at-first*RATE


def similarity(x, i, y, j):
    """Signed normalized correlation at the best local lag on a common PCM grid."""
    # 0.5 s around the landmark or the available support of a short clip.
    tolerance = RATE//200
    left = min(RATE//4, i, j)-tolerance
    right = min(RATE//4, len(x)-i, len(y)-j)-tolerance
    if min(left, right) < 1 or left+right < 400:
        return 0., 0, 0
    first = x[i-left:i+right].astype(np.float64)
    search = y[j-left-tolerance:j+right+tolerance].astype(np.float64)
    first -= first.mean()
    n = len(first)
    best = (0., 0., n)
    # A cut on the original clock need not start on an integer 8 kHz sample.
    # Try eight sub-sample phases without interpolating the protected waveform.
    up = convert(search, RATE, 8*RATE).astype(np.float64)
    for phase in range(8):
        y = search if phase == 0 else up[phase::8]
        num = correlate(y, first, mode="valid", method="direct")
        s = np.r_[0., y.cumsum()]
        z = np.r_[0., (y**2).cumsum()]
        power = (z[n:]-z[:-n]) - (s[n:]-s[:-n])**2/n
        den = np.sqrt(np.maximum(0., power * (first @ first)))
        rho = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-15)
        k = int(np.argmax(abs(rho)))
        if abs(rho[k]) > abs(best[0]):
            best = float(np.clip(rho[k], -1., 1.)), k-tolerance+phase/8, n
    return best


def exact(index):
    seen = defaultdict(list)
    matches = defaultdict(set)
    for i, row in enumerate(index):
        for label, fields in (("file", ("source_sha", "file_sha")), ("pcm_f32", ("source_pcm", "pcm"))):
            for field in fields:
                if field not in row or (field == "pcm" and row["collection"] == "ssl"):
                    continue
                digest = row[field]
                for j in seen[label, digest]:
                    if i != j and eligible(index[j]["collection"], row["collection"]):
                        matches[j, i].add(label)
                seen[label, digest].append(i)
    return matches


def load(roots):
    meta = []
    data = []
    seen = set()
    for folder in roots:
        receipt = read(folder/"proof.json")
        if (sha256(folder/"index.jsonl") != receipt["index"] or
                sha256(folder/"landmarks.bin") != receipt["features"]):
            raise ValueError("changed fingerprints")
        if receipt.get("projection") != sha256(Path(__file__).with_name("fingerprint.py")):
            raise ValueError("incompatible fingerprint generator")
        a = np.fromfile(folder/"landmarks.bin", dtype=DTYPE)
        if len(a) != receipt["rows"] or a["file"].max() >= receipt["files"]:
            raise ValueError("fingerprint index")
        a["file"] += len(meta)
        data.append(a)
        for r in rows(folder/"index.jsonl"):
            marker = r["collection"], r["id"]
            if marker in seen:
                raise ValueError("listed twice")
            seen.add(marker)
            meta.append(r)
    return meta, np.concatenate(data)


def probe(x, hz, other):
    """The positive controls include a non-aligned cut, amplitude change and new rate."""
    ref = convert(x, hz, RATE)
    signal = x[round(hz*.13791):round(hz*2.89731)]
    raw = convert(signal, hz, 16000)
    encoded = np.rint(np.clip(.7*raw, -1., 1.)*32767).astype("<i2")
    variants = {"original": ref, "renamed": ref.copy(), "cut": convert(signal, hz, RATE),
                "reencoded": convert(encoded.astype(np.float32)/32768, 16000, RATE),
                "unrelated": other}
    original = landmarks(ref)
    results = {}
    for name, y in variants.items():
        part = landmarks(y)
        part["file"] = 1
        index = [dict(collection="ssl"), dict(collection="field")]
        hits, _ = find_candidates(index, np.concatenate((original, part)), verbose=False)
        if hits:
            rho, lag, n, dist = max(
                ((*similarity(ref, a, y, b), h) for h, a, b in hits[0, 1]), key=lambda r: abs(r[0]))
        else:
            dist, rho, lag, n = None, 0., 0, 0
        results[name] = dict(found=bool(abs(rho) >= .9), correlation=rho, delta=dist, lag=lag, samples=n)
    return results


def controls(index, count):
    pool = sorted((v for v in index if v["collection"] != "ssl" and v["frames"]/v["rate"] >= 4 and v["rate"] >= 16000),
                  key=lambda r: r["id"])
    if len(pool) < count*2:
        raise ValueError("too few control recordings")

    def audio(item):
        with sf.SoundFile(item["path"]) as f:
            return f.read(item["rate"]*4, dtype="float32", always_2d=True)[:, item["channel"]]
    details = []
    for i, r in enumerate(pool[:count]):
        other = pool[-i-1]
        v = probe(audio(r), r["rate"], convert(audio(other), other["rate"], RATE))
        details.append(dict(id=r["id"], negative=other["id"], results=v))
    return details


def verify(roots, out, n_controls):
    index, fingerprints = load(roots)
    log("loaded", files=len(index), anchors=len(fingerprints))
    anchors = len(fingerprints)
    probes = controls(index, n_controls)
    passed = {tag: sum(r["results"][tag]["found"] for r in probes) for tag in probes[0]["results"]}
    save(out/"controls.json", dict(count=n_controls, positives=passed, details=probes))
    direct = exact(index)
    ssl_only = any(r["collection"] == "ssl" for r in index)
    if ssl_only:
        # The supervised-only audit runs once. Do not repeat its correlations
        # every time another acquisition partition becomes available.
        direct = {pair: v for pair, v in direct.items() if any(index[k]["collection"] == "ssl" for k in pair)}
    hits, diagnostics = find_candidates(index, fingerprints, ssl_only=ssl_only)
    del fingerprints
    log("candidate_scan", exact=len(direct), acoustic=len(hits), controls=passed)
    results = []
    last = time.monotonic()
    def inspect(pair):
        a, b = (index[j] for j in pair)
        record = dict(left=a["id"], right=b["id"], source=[a["source"], b["source"]],
                      collection=[a["collection"], b["collection"]], exact=sorted(direct.get(pair, ())))
        if pair in hits:
            tests = []
            for h, t, u in hits[pair]:
                tests.append((*similarity(*snippet(a, t), *snippet(b, u)), h, t, u))
                if abs(tests[-1][0]) >= .9:
                    break
            rho, lag, length, distance, i, j = max(tests, key=lambda r: abs(r[0]))
            record.update(correlation=rho, lag=lag, window=length, offset=[i, j], hamming=distance)
        record["hold"] = bool(record["exact"] or abs(record.get("correlation", 0)) >= .90)
        return record

    pairs = sorted(hits.keys() | direct.keys())
    with ThreadPoolExecutor(max_workers=int(os.environ.get("MMB_CPU", 1))) as pool:
        for start in range(0, len(pairs), 1024):
            for record in pool.map(inspect, pairs[start:start+1024]):
                results.append(record)
                if time.monotonic()-last > 55:
                    log("correlation", done=len(results), total=len(pairs))
                    last = time.monotonic()
    quarantined = sorted({r[k] for r in results if r["hold"]
                          for k, source in zip(("left", "right"), r["collection"]) if source == "ssl"})
    receipt = dict(sources={str(k): sha256(k/"proof.json") for k in roots}, files=len(index),
                   landmarks=anchors, ssl_only=ssl_only, candidates=len(results), exact=len(direct), controls=passed,
                   ignored=diagnostics, review_required=quarantined, matches=sum(r["hold"] for r in results),
                   pairs=write_rows(out/"candidates.jsonl", results),
                   control_sha=sha256(out/"controls.json"))
    save(out/"audit.json", receipt)
    log("overlap_end", holds=len(quarantined), matches=receipt["matches"], controls=passed)
    if quarantined or any(n != (0 if k == "unrelated" else n_controls) for k, n in passed.items()):
        raise ValueError("resolve candidates or controls before accepting SSL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--controls", type=int, default=32)
    args = parser.parse_args()
    verify(args.roots, args.out, args.controls)
