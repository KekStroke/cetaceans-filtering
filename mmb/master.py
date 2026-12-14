"""Versioned lossless mono masters. Raw objects have a job-local lifetime."""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np
import soundfile as sf
from scipy.signal import firwin, resample_poly

from .bandwidth import convert
from .collection import DORI, REV, client, get, node, plan, stem
from .io import key, log, read, reserve, save, sha256

RATE = 32000
WINDOW = 80000


class Exclusion(ValueError):
    """Verified source defect. Transfer and storage failures are retryable instead."""


def catalog(path):
    found = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = Path(row["filename"]).name
            if not name.startswith(("ICLISTENHF1353_", "ICLISTENHF1266_", "ICLISTENHF1253_", "ICLISTENHF1293_",
                                    "JASCOAMARHYDROPHONEE000186_", "NAXYS_HYD_007_")):
                continue
            record = {k: row[k] for k in ("lat", "lon", "depth", "doi", "license", "date")}
            if name in found and found[name] != record:
                old = found[name]
                if old is None:
                    continue
                if any(old[k] != record[k] for k in ("lat", "lon", "depth", "doi", "license")):
                    found[name] = None
                    continue
            found[name] = record
    log("dori_join", parents=len(found), conflicting=sum(v is None for v in found.values()))
    return found


def inventory(s, folder):
    name = folder / (stem(s) + ".jsonl.gz")
    rec = read(name.with_suffix(".receipt"))
    if sha256(name) != rec["sha256"] or rec["stratum"] != s["stratum"]:
        raise ValueError("inventory checksum")
    with gzip.open(name, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def source(s, r):
    u = urlsplit(s["catalog_or_prefix"])
    name = quote(r["name"], safe="/_.-")
    if u.scheme == "s3":
        return f"https://{u.netloc}.s3.us-west-2.amazonaws.com/{name}"
    if u.scheme == "gs":
        return f"https://storage.googleapis.com/{u.netloc}/{name}?generation={r['revision']}"
    if u.scheme == "hf":
        return f"https://huggingface.co/datasets/{DORI}/resolve/{REV}/{name}"
    raise ValueError("invalid scheme")


def range_download(url, dst, size, etag, workers, generation=None):
    """Use a small number of independent HTTP connections only for slow large objects."""
    if not 1 <= workers <= 8 or size <= 0 or bool(etag) == bool(generation):
        raise ValueError("range reader requires a pinned object")
    step = 8 * 2**20
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    start = last = time.monotonic()

    def fetch(first):
        end = min(first+step, size)
        cursor = first
        for attempt in range(6):
            headers = {"Range": f"bytes={cursor}-{end-1}", "Accept-Encoding": "identity"}
            if etag:
                headers["If-Match"] = f'"{etag}"'
            try:
                t0 = time.monotonic()
                with client().get(url, stream=True, headers=headers, timeout=(12, 15)) as response:
                    response.raise_for_status()
                    if (response.status_code != 206 or
                            response.headers.get("Content-Range") != f"bytes {cursor}-{end-1}/{size}" or
                            (etag and response.headers.get("ETag", "").strip('"') != etag) or
                            (generation and response.headers.get("X-Goog-Generation") != generation)):
                        raise IOError("wrong range or version")
                    for block in response.iter_content(128*1024):
                        if cursor + len(block) > end or os.pwrite(fd, block, cursor) != len(block):
                            raise IOError("short range write")
                        cursor += len(block)
                        # A slow but non-idle stream can otherwise hold every worker for minutes.
                        # Only retry the missing suffix, always with the original object pin.
                        if attempt < 3 and cursor < end and time.monotonic()-t0 > 35:
                            raise TimeoutError("slow partial range")
                    if cursor != end:
                        raise IOError("truncated range")
                    return cursor-first
            except Exception as exc:
                if attempt == 5 or cursor == end:
                    raise IOError(f"range failed {type(exc).__name__}") from None
                time.sleep(2**attempt)
    try:
        total = 0
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(fetch, i) for i in range(0, size, step)]
            for future in as_completed(futures):
                total += future.result()
                if time.monotonic()-last > 55:
                    log("ranges", bytes=total, size=size, workers=workers)
                    last = time.monotonic()
        if total != size or os.fstat(fd).st_size != size:
            raise IOError("range accounting")
        log("ranges_end", size=size, workers=workers, seconds=time.monotonic()-start)
    finally:
        os.close(fd)


def download(s, r, dst):
    url = source(s, r)
    size = r["bytes"]
    kind = urlsplit(s["catalog_or_prefix"]).scheme
    etag = r["revision"] if kind == "s3" else ""
    checksum = None
    if kind == "hf":
        resp = client().head(url, allow_redirects=False, timeout=(15, 60))
        resp.raise_for_status()
        tag = resp.headers.get("X-Linked-Etag", "").strip('"')
        if len(tag) == 64:
            checksum = tag
        if resp.headers.get("X-Linked-Size"):
            size = int(resp.headers["X-Linked-Size"])
    readers = int(os.environ.get("MMB_RANGES", "1"))
    if readers > 1 and kind in ("s3", "gs") and size >= 128*2**20:
        range_download(url, dst, size, etag, readers, str(r["revision"]) if kind == "gs" else None)
    elapsed = time.monotonic()
    for attempt in range(6):
        start = dst.stat().st_size if dst.exists() else 0
        if size and start == size:
            break
        headers = {"Accept-Encoding": "identity"}
        if etag:
            headers["If-Match"] = '"' + etag + '"'
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with get(url, stream=True, headers=headers) as resp:
                if etag and resp.headers.get("ETag", "").strip('"') != etag:
                    raise IOError("S3 identity changed")
                if start and resp.status_code == 200:
                    start = 0
                if start and not resp.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise IOError("wrong resume range")
                with dst.open("ab" if start else "wb") as f:
                    for block in resp.iter_content(2**20):
                        f.write(block)
                        if f.tell() > (size or 5 * 2**30):
                            raise IOError("source too large")
                        if time.monotonic() - elapsed >= 55:
                            log("transfer", stratum=stem(s), bytes=f.tell(), total=size)
                            elapsed = time.monotonic()
            if size and dst.stat().st_size != size:
                raise IOError("source incomplete")
            break
        except Exception as e:
            if attempt == 5:
                raise IOError(f"download failed {type(e).__name__}") from None
            time.sleep(2**attempt)
    parts, sha, md5 = [], hashlib.sha256(), hashlib.md5()
    part = 8 * 2**20
    if "-" in etag:
        resp = client().head(url, params={"partNumber": 1}, timeout=(10, 30))
        length = int(resp.headers.get("Content-Length", 0))
        if 0 < length < size:
            part = length
    with dst.open("rb") as f:
        for chunk in iter(lambda: f.read(part), b""):
            parts.append(hashlib.md5(chunk).digest())
            sha.update(chunk)
            md5.update(chunk)
    if etag:
        calc = (hashlib.md5(b"".join(parts)).hexdigest() + "-" + str(len(parts))
                if "-" in etag else md5.hexdigest())
        if calc != etag:
            raise IOError("multipart digest mismatch")
    if r["md5"] and base64.b64encode(md5.digest()).decode() != r["md5"]:
        raise IOError("GCS MD5 mismatch")
    if checksum and checksum != sha.hexdigest():
        raise IOError("LFS digest mismatch")
    return sha.hexdigest(), bool(checksum or etag or r["md5"])


@lru_cache(maxsize=12)
def kernel(fs):
    k = max(fs, RATE) // math.gcd(fs, RATE)
    return firwin(20*k + 1, 1/k, window=("kaiser", 8.6)).astype(np.float32)


def converted(src, channel, duration=30):
    """Read phase-aligned chunks with FIR support on both sides."""
    fs = src.samplerate
    g = math.gcd(fs, RATE)
    down, up = fs//g, RATE//g
    step = down * max(1, duration * fs // down)
    halo = down * max(1, math.ceil((12*max(down, up)/up + 64)/down))
    cursor = 0
    while True:
        left = max(0, cursor - halo)
        src.seek(left)
        buf = src.read(step + halo + cursor-left, dtype="float32", always_2d=True)
        x = buf[:, channel]
        n = min(step, len(buf) - (cursor-left))
        if n <= 0:
            break
        if not np.isfinite(x).all():
            raise Exclusion("non-finite samples")
        y = resample_poly(x, up, down, window=kernel(fs), padtype="constant") if up != down else x
        offset = (cursor - left) // down * up
        yield buf[cursor-left:cursor-left+n], y[offset:offset + (n * up + down - 1) // down]
        cursor += n
        if n < step:
            break


def encode(s, src_path, tmp):
    channel = int(s["source_channel_0based"])
    pcm = hashlib.sha256()
    src_pcm = hashlib.sha256()
    frames = nout = clipped = 0
    high, rms = [], None
    with sf.SoundFile(src_path) as src, sf.SoundFile(
            tmp, "w", samplerate=RATE, channels=1, format="FLAC", subtype="PCM_24") as dst:
        fs, ch, bits = src.samplerate, src.channels, src.subtype
        if channel >= ch or bits not in ("PCM_16", "PCM_24") or fs not in map(int, s["observed_rate_hz"].split(",")):
            raise Exclusion(f"unexpected format {fs}/{ch}/{bits}")
        # ffmpeg streaming FLAC can report unknown length and reject seeking.
        if s["family"] == "Orcasound":
            # libsndfile's high-level block iterator seeks backwards on its
            # final short read. Unknown-length FLAC has no seekable frame count.
            chunks = []
            while True:
                a = np.empty((65536, ch), np.float32)
                got = sf._snd.sf_readf_float(src._file, sf._ffi.cast("float *", a.ctypes.data), len(a))
                if got < 0 or sf._snd.sf_error(src._file):
                    raise Exclusion("Orcasound streaming decode")
                if not got:
                    break
                chunks.append(a[:got])
                if len(chunks) > 512:
                    raise Exclusion("unexpected streaming duration")
            if not chunks:
                raise Exclusion("empty streaming FLAC")
            x = np.concatenate(chunks)
            if not np.isfinite(x).all():
                raise Exclusion("non-finite streaming FLAC")
            blocks = [(x, convert(x[:, channel], fs, RATE))]
        else:
            blocks = converted(src, channel)
        rms = np.zeros(ch)
        for x, y in blocks:
            frames += len(x)
            rms += np.einsum("ij,ij->j", x, x, dtype=np.float64)
            src_pcm.update(np.ascontiguousarray(x[:, channel], dtype="<f4"))
            nout += len(y)
            if len(y) >= RATE:
                f = y[len(y)//2 - RATE//2:len(y)//2 + RATE//2]
                spec = abs(np.fft.rfft(np.hanning(RATE)*f))**2
                high.append(float(10*np.log10((1e-20+spec[8500:15000].sum())/(1e-20+spec[1000:8000].sum()))))
            if not np.isfinite(y).all():
                raise Exclusion("non-finite master")
            q = np.rint(y * 8388608)
            clipped += int(((q < -8388608) | (q >= 8388608)).sum())
            codes = np.ascontiguousarray(q.clip(-8388608, 8388607).astype("<i4") << 8)
            pcm.update(codes)
            dst.write(codes)
        if frames != len(src) and 0 < len(src) < 2**50:
            raise Exclusion("source frame mismatch")
    if nout < WINDOW or nout != (frames*RATE + fs-1)//fs or rms[channel] == 0 or clipped:
        raise Exclusion(f"invalid master frames={nout}, clipped={clipped}, zero={rms[channel]==0}")
    with sf.SoundFile(tmp) as test:
        verify = hashlib.sha256()
        if test.samplerate != RATE or test.channels != 1 or len(test) != nout or test.subtype != "PCM_24":
            raise IOError("FLAC header")
        for block in test.blocks(blocksize=2**18, dtype="int32"):
            verify.update(np.ascontiguousarray(block, dtype="<i4"))
        if verify.digest() != pcm.digest():
            raise IOError("FLAC PCM readback failed")
    return dict(source_frames=frames, source_channels=ch, channel=channel, source_header_hz=fs,
                source_valid_bits=int(bits[-2:]), source_pcm_sha256=src_pcm.hexdigest(),
                rms_dbfs=(10*np.log10(1e-20 + rms / frames)).tolist(),
                high_to_low_db_median=float(np.median(high)) if high else None,
                parent_n_samples_32k=nout, master_pcm_sha256=pcm.hexdigest(),
                master_hz=RATE, master_subtype="PCM_24", quantization="nearest-even-24bit",
                clipped=clipped, block_start_sample_32k=0, source_ceiling_hz=None, passband_hz=None,
                bandwidth_evidence="delivered original, instrument and spectral screening required",
                eligible_max_hz=None, exclusion_reason=None)


def retrieve(s, r, root, dori):
    src_url = source(s, r)
    start = time.monotonic()
    pid = key(src_url, r["revision"], s["source_channel_0based"])
    target = root / "masters" / stem(s) / pid[:2]
    target.mkdir(exist_ok=True, parents=True)
    path, receipt = target / (pid+".flac"), target / (pid+".json")
    if receipt.exists():
        rec = read(receipt)
        if rec["source_uri"] != src_url or rec["master_bytes"] != path.stat().st_size:
            raise IOError("changed receipt")
        return rec
    reserve(root, 2*2**30)
    extra = {}
    if s["family"] == "DORI-ONC":
        extra = dori.get(Path(r["name"]).name)
        if not extra or not extra.get("doi"):
            raise Exclusion("DORI DOI missing")
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / "original"
        checksum, matched = download(s, r, raw)
        flac = Path(scratch) / "master.flac"
        rec = encode(s, raw, flac)
        rec.update(master_path=str(path), master_sha256=sha256(flac), master_bytes=flac.stat().st_size,
                   family=s["family"], stratum=s["stratum"], parent_id=pid, source_uri=src_url,
                   revision=r["revision"], source_sha256=checksum, source_bytes=raw.stat().st_size,
                   supplier_digest_checked=matched, node=node(s), utc=r["utc"], modified=r["modified"],
                   recorder=s["recorder_id"], hydrophone=s["hydrophone"], metadata=extra,
                   transform="scipy.resample_poly Kaiser 8.6, zero pad; mono FLAC24")
        reserve(root, rec["master_bytes"])
        stage = target / (pid + ".part")
        shutil.copyfile(flac, stage)
        if sha256(stage) != rec["master_sha256"]:
            raise IOError("master transfer digest")
        os.replace(stage, path)
    rec["seconds_to_prepare"] = time.monotonic()-start
    save(receipt, rec)
    return rec


def pilot(s, root, dori):
    it = inventory(s, root / "inventory")
    candidate = min(it, key=lambda r: key("MMB21", "pilot", r["name"]))
    log("object", stratum=stem(s), name=candidate["name"], bytes=candidate["bytes"])
    rec = retrieve(s, candidate, root, dori)
    log("prepared", stratum=stem(s), input=rec["source_bytes"], output=rec["master_bytes"],
        elapsed=rec["seconds_to_prepare"], seconds=rec["parent_n_samples_32k"]/RATE)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    data = plan(args.plan)
    todo = {}
    for s in data:
        if not args.only or stem(s) in args.only:
            todo.setdefault(s["family"], s)
    dori = catalog(args.root / "inventory/DORI.csv")
    log("start", dori=len(dori), workers=args.workers, families=list(todo))
    failures, done = {}, {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(pilot, s, args.root, dori): fam for fam, s in todo.items()}
        for f in as_completed(futures):
            name = futures[f]
            try:
                done[name] = f.result()
            except Exception as e:
                failures[name] = f"{type(e).__name__}: {str(e)[:150].split('?')[0]}"
                log("failed", family=name, reason=failures[name])
            save(args.out / "pilot.json", dict(completed=done, errors=failures))
    log("finish", verified=len(done), failed=len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
