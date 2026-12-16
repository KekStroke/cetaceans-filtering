"""Metadata and bounded byte-range pilot on the public MBARI 16 kHz archive."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import re
import struct
import time
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

from mmb.io import log, read, save, sha256, write_rows

BASE = "https://pacific-sound-16khz.s3.amazonaws.com"
PATTERN = re.compile(r"^(\d{4})/(\d{2})/MARS-(\d{8})T000000Z-16kHz\.wav$")


def listing(session):
    params = {"list-type": "2", "max-keys": "1000"}
    files = []
    previous = set()
    for page in range(24):
        with session.get(BASE + "/", params=params, timeout=(10, 50)) as response:
            response.raise_for_status()
            root = ET.fromstring(response.content)
        for item in root.findall("{*}Contents"):
            key = item.findtext("{*}Key")
            match = PATTERN.fullmatch(key)
            if not match or match[1] + match[2] != match[3][:6]:
                continue
            day = dt.datetime.strptime(match[3], "%Y%m%d").date()
            files.append(
                dict(
                    key=key,
                    day=day.isoformat(),
                    etag=item.findtext("{*}ETag"),
                    size=int(item.findtext("{*}Size")),
                    updated=item.findtext("{*}LastModified"),
                )
            )
        log("listed", page=page, n=len(files))
        if root.findtext("{*}IsTruncated") == "false":
            return files
        token = root.findtext("{*}NextContinuationToken")
        if not token or token in previous:
            raise ValueError("incomplete listing")
        previous.add(token)
        params["continuation-token"] = token
    raise ValueError("too many pages")


def get_bytes(session, row, offset, n):
    if not PATTERN.fullmatch(row["key"]) or not (0 <= offset < offset + n <= row["size"]):
        raise ValueError("invalid byte span")
    last = offset + n - 1
    with session.get(
        BASE + "/" + row["key"],
        headers={
            "Range": f"bytes={offset}-{last}",
            "If-Match": row["etag"],
            "Accept-Encoding": "identity",
        },
        stream=True,
        timeout=(15, 90),
    ) as resp:
        if (
            resp.status_code != 206
            or resp.headers.get("ETag") != row["etag"]
            or resp.headers.get("Content-Range") != f"bytes {offset}-{last}/{row['size']}"
            or int(resp.headers.get("Content-Length", "0")) != n
        ):
            raise ValueError(f"range not verified ({resp.status_code})")
        data = resp.content
    if len(data) != n:
        raise ValueError("incomplete range")
    return data


def layout(head, size):
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise ValueError("non-WAVE")
    pos = 12
    align = None
    while pos + 8 <= len(head):
        tag, n = struct.unpack_from("<4sI", head, pos)
        pos += 8
        if tag == b"fmt ":
            kind, channels, hz, bps, align, bits = struct.unpack_from("<HHIIHH", head, pos)
            if (
                kind == 65534
                and n >= 40
                and head[pos + 24 : pos + 40] == bytes.fromhex("0100000000001000800000aa00389b71")
            ):
                kind = 1
            if (
                (kind, channels, hz) != (1, 1, 16000)
                or bits not in (16, 24)
                or align * 8 != bits
                or bps != hz * align
            ):
                raise ValueError(f"unsupported WAV parameters {kind}/{channels}/{hz}/{bits}")
        if tag == b"data":
            if (
                not align
                or n % align
                or pos + n > size
                or not 5 * 3600 * 16000 <= n // align <= 86400 * 16000
            ):
                raise ValueError("unexpected PCM duration")
            return dict(
                offset=pos,
                align=align,
                frames=n // align,
                hz=16000,
                header_sha=hashlib.sha256(head[:pos]).hexdigest(),
            )
        pos += n + n % 2
    raise ValueError("no PCM header")


def allowed(files, days):
    blocked = {dt.date.fromisoformat(d) + dt.timedelta(days=j) for d in days for j in (-1, 0, 1)}
    etags = Counter(r["etag"] for r in files)
    dates = Counter(r["day"] for r in files)
    return [
        r
        for r in files
        if dt.date.fromisoformat(r["day"]) not in blocked
        and r["size"] >= 5 * 3600 * 16000 * 2
        and etags[r["etag"]] == 1
        and r["etag"]
        and dates[r["day"]] == 1
    ]


def run(exclude, expected, out):
    if sha256(exclude) != expected:
        raise ValueError("calendar hash")
    days = read(exclude)["excluded"]
    session = requests.Session()
    files = listing(session)
    candidates = allowed(files, days)
    digest = write_rows(out / "inventory.jsonl", files)
    order = sorted(candidates, key=lambda r: hashlib.sha256(("2027:" + r["key"]).encode()).digest())
    audit = dict(
        url=BASE,
        source="MBARI Pacific Sound",
        license="CC BY 4.0",
        files=len(files),
        first=min(r["day"] for r in files),
        last=max(r["day"] for r in files),
        blocked_days=len(days),
        candidates=len(candidates),
        inventory=digest,
        calendar=expected,
        dates=write_rows(out / "candidates.jsonl", order),
        upper_hours=5 * len(candidates),
        disclaimer="Metadata only. Dates and bytes do not prove usable or independent audio.",
    )
    save(out / "calendar.json", audit)
    checks = []
    for row in order[:4]:
        begin = time.monotonic()
        view = layout(get_bytes(session, row, 0, 65536), row["size"])
        first = 16000 * 60 * 10
        n = 16000 * 60 * view["align"]
        data = get_bytes(session, row, view["offset"] + first * view["align"], n)
        checks.append(
            dict(
                key=row["key"],
                layout=view,
                first_frame=first,
                nonconstant=len(set(data[:4096])) > 1,
                sha256=hashlib.sha256(data).hexdigest(),
                seconds=time.monotonic() - begin,
                n=n,
            )
        )
    save(out / "pilot.json", dict(**audit, checks=checks))
    if len(checks) != 4 or not all(r["nonconstant"] for r in checks):
        raise ValueError("pilot")
    log("pilot_complete", days=len(order), upper_hours=audit["upper_hours"], errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exclude", type=Path)
    p.add_argument("expected")
    run(**vars(p.parse_args()), out=Path(os.environ["MMB_OUT"]))
