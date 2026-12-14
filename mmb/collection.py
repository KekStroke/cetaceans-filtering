"""Enumerate only the 56 v3 strata. No audio or credentials in the index."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import gzip
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .io import canonical, log, read, reserve, save, sha256

PLAN = "3c678334e44c8046e18e92b5c2019e8040dffe04fe83c2fe809f6de1e1cfa7ca"
DORI = "DORI-SRKW/DORI-ONC"
REV = "0abd944798351c1e251dd4c37c25e5c86ee13d71"
LOCAL = threading.local()


def client():
    if not hasattr(LOCAL, "session"):
        session = requests.Session()
        retry = Retry(total=5, backoff_factor=1, status_forcelist=(408, 429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        LOCAL.session = session
    return LOCAL.session


def get(url, **kwargs):
    r = client().get(url, timeout=(20, 90), **kwargs)
    r.raise_for_status()
    return r


def plan(path):
    if sha256(path) != PLAN:
        raise ValueError("wrong release of ssl_collection_plan.tsv")
    with path.open(encoding="utf-8-sig") as stream:
        data = list(csv.DictReader(stream, delimiter="\t"))
    for s in data:
        n = Decimal(s["pilot_h"]) * 1440
        if n <= 0 or n % 20:
            raise ValueError(s["stratum"])
        s.update(train=int(n * 19 / 20), validation=int(n / 20))
    if len({s["stratum"] for s in data}) != 56 or sum(s["train"] for s in data) != 410400:
        raise ValueError("quota mismatch")
    return sorted(data, key=lambda r: (r["family"], r["stratum"]))


def stem(s):
    return s["stratum"].replace(":", "_")


def node(s):
    name = s["stratum"]
    if name.startswith("SanctSound"):
        return "SanctSound/" + name.split("_")[1]
    if name.startswith("dep"):
        return "BOEM/" + name.split("_")[-1]
    if name.startswith("rpi_"):
        return "Orcasound/" + name.split(":")[0]
    if s["family"] == "DORI-ONC":
        return "DORI/" + name
    return "MBARI/MARS"


def instant(name):
    short = re.search(r"_(\d{12})(?:_[a-zA-Z0-9-]+)?\.flac$", name)
    if short and name.startswith("SanctSound_"):
        return dt.datetime.strptime("20" + short[1], "%Y%m%d%H%M%S")
    match = re.search(r"(?<!\d)(20\d{2})-?(\d{2})-?(\d{2})[T_](\d{2})-?(\d{2})-?(\d{2})(\.\d+)?(?!\d)", name)
    if match is None:
        raise ValueError(f"no UTC field in {name!r}")
    return dt.datetime(*map(int, match.groups()[:6]),
                       microsecond=int(((match[7] or "")[1:] + "000000")[:6]))


def gcs(bucket, prefix):
    params = dict(prefix=prefix, maxResults=1000,
                  fields="items(name,size,generation,md5Hash,crc32c),nextPageToken")
    while True:
        page = get(f"https://storage.googleapis.com/storage/v1/b/{bucket}/o", params=params).json()
        for row in page.get("items", []):
            yield row["name"], int(row["size"]), row["generation"], row.get("md5Hash", ""), ""
        if not page.get("nextPageToken"):
            return
        params["pageToken"] = page["nextPageToken"]


def s3(bucket, prefix):
    params = {"list-type": 2, "max-keys": 1000, "prefix": prefix}
    while True:
        root = ET.fromstring(get(f"https://{bucket}.s3.us-west-2.amazonaws.com/", params=params).content)
        for obj in root.findall("{*}Contents"):
            yield (obj.findtext("{*}Key"), int(obj.findtext("{*}Size")),
                   obj.findtext("{*}ETag").strip('"'), "", obj.findtext("{*}LastModified"))
        if root.findtext("{*}IsTruncated") != "true":
            return
        params["continuation-token"] = root.findtext("{*}NextContinuationToken")
        if not params["continuation-token"]:
            raise ValueError("truncated listing without token")


def dori_index(out):
    dst = out / "DORI.csv"
    if not dst.exists():
        with get(f"https://huggingface.co/datasets/{DORI}/resolve/{REV}/DORI.csv", stream=True) as r:
            with dst.with_suffix(".part").open("wb") as f:
                for block in r.iter_content(2**20):
                    f.write(block)
        os.replace(dst.with_suffix(".part"), dst)
    with dst.open(encoding="utf-8-sig") as f:
        header = next(f)
    log("dori_metadata", fields=header[:450], bytes=dst.stat().st_size, digest=sha256(dst))
    names = get(f"https://huggingface.co/api/datasets/{DORI}/revision/{REV}").json()
    if names["sha"] != REV:
        raise ValueError("unexpected HF revision")
    return [(v["rfilename"], v.get("size"), REV, "", "") for v in names["siblings"]]


def entries(s, dori):
    uri = s["catalog_or_prefix"]
    scheme, bucket, prefix, _, _ = urlsplit(uri)
    prefix = prefix.lstrip("/")
    start, stop = (s[k] for k in ("utc_from_inclusive", "utc_until_exclusive"))
    if scheme == "gs":
        stream = gcs(bucket, prefix)
    elif scheme == "s3" and bucket == "audio-orcasound-net":
        months = range(int(start[5:7]), int(start[5:7]) + 3)
        stream = (row for m in months for row in s3(bucket, f"{prefix}2025-{m:02d}-"))
    elif scheme == "s3":
        stream = s3(bucket, prefix)
    elif scheme == "hf" and dori:
        stream = dori
    else:
        raise ValueError(s["stratum"])
    for name, size, revision, md5, modified in stream:
        if scheme == "hf":
            if not re.fullmatch(r"train_(\d{4})/" + re.escape(s["stratum"]) + r"_\1\d{4}T[^/]*\.flac", name):
                continue
        elif not name.startswith(prefix) or not fnmatch.fnmatchcase(name[len(prefix):], s["selector"]):
            continue
        t = instant(name.split("/")[-1])
        if not start <= t.date().isoformat() < stop:
            continue
        if s["stratum"].startswith("SanctSound") and s["recorder_id"].split()[-1] not in name:
            raise ValueError(f"recorder mismatch {name}")
        yield dict(name=name, utc=t.isoformat(), bytes=size, revision=revision,
                   md5=md5, modified=modified)


def publish(s, out, dori):
    dst = out / (stem(s) + ".jsonl.gz")
    receipt = dst.with_suffix(".receipt")
    if dst.exists() and receipt.exists():
        old = read(receipt)
        if old["plan"] == PLAN and sha256(dst) == old["sha256"]:
            return old
    reserve(out, 256 * 2**20)
    count, size, days, last = 0, 0, Counter(), time.monotonic()
    with gzip.open(dst.with_suffix(".part"), "wt", compresslevel=2, encoding="utf-8", newline="\n") as f:
        for row in entries(s, dori):
            f.write(canonical(row) + "\n")
            count += 1
            size += row["bytes"] or 0
            days[row["utc"][:10]] += 1
            if time.monotonic() - last >= 60:
                log("listing", stratum=stem(s), objects=count)
                last = time.monotonic()
    if len(days) < 3:
        raise ValueError(f"insufficient dates ({len(days)})")
    os.replace(dst.with_suffix(".part"), dst)
    rec = dict(plan=PLAN, stratum=s["stratum"], node=node(s), count=count, days=days,
               listed_bytes=size, sha256=sha256(dst))
    save(receipt, rec)
    log("listed", stratum=stem(s), objects=count, dates=len(days))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sanct-only", action="store_true")
    args = ap.parse_args()
    data = plan(args.plan)
    if args.sanct_only:
        data = [s for s in data if s["stratum"].startswith("SanctSound_")]
    args.out.mkdir(parents=True, exist_ok=True)
    log("start", workers=args.workers, strata=len(data), digest=PLAN)
    done, errors = [], {}
    try:
        dori = None if args.sanct_only else dori_index(args.out)
    except Exception as e:
        log("dori_error", kind=type(e).__name__, status=getattr(getattr(e, "response", None), "status_code", None))
        dori = None
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(publish, s, args.out, dori): s for s in data}
        for future in as_completed(futures):
            name = stem(futures[future])
            try:
                done.append(future.result())
            except Exception as e:
                errors[name] = str(e)[:200] if isinstance(e, ValueError) else type(e).__name__
                log("error", stratum=name, detail=errors[name])
    summary = dict(plan=PLAN, complete=len(done), errors=errors, objects=sum(r["count"] for r in done))
    save(args.out / ("sanct.json" if args.sanct_only else "inventory.json"), summary)
    log("complete", **summary)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
