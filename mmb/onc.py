"""Cross-check provider identifiers against public ONC metadata, with no label fields."""
import argparse
import re
import time
import csv
import datetime as dt
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .collection import client, plan
from .io import log, save, sha256, write_rows
from .master import inventory

DOI = re.compile(r"(10\.34943/[a-zA-Z0-9_-]+)$")


def norm_doi(value):
    m = DOI.search(value.strip())
    return m[1].lower() if m else None


def metadata(ident):
    url = "https://api.datacite.org/dois/"+ident
    try:
        response = client().get(url, timeout=(12, 28))
        record = dict(doi=ident, url=url, status=response.status_code,
                      retrieved=dt.datetime.now(dt.timezone.utc).isoformat())
        if response.ok:
            attrs = response.json()["data"]["attributes"]
            if attrs["doi"].lower() != ident:
                raise ValueError("incorrect DOI")
            record.update({k: attrs.get(k) for k in
                          ("titles", "publisher", "version", "descriptions", "dates", "geoLocations",
                           "rightsList", "url", "relatedIdentifiers", "subjects", "updated")})
        return record
    except Exception as exc:
        return dict(doi=ident, status=type(exc).__name__)


def collect(spec, root, out):
    lookup = {Path(r["name"]).name: (s["stratum"], r["utc"])
              for s in plan(spec) if s["family"] == "DORI-ONC"
              for r in inventory(s, root/"inventory")}
    ref = defaultdict(set)
    path = root/"inventory/DORI.csv"
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = Path(row["filename"]).name
            if k in lookup:
                ref[k].add(tuple(row[x] for x in ("doi", "license", "lat", "lon", "depth")))
    ids = sorted({norm_doi(v[0]) for values in ref.values() for v in values if norm_doi(v[0])})
    digest = write_rows(out/"filenames.jsonl", (
        dict(name=k, instrument=s, utc=t, records=sorted(ref[k])) for k, (s, t) in sorted(lookup.items())))
    log("catalog_named", resolved=len(ids), files=len(lookup))
    start = time.monotonic()
    res = {}
    with ThreadPoolExecutor(2) as worker:
        for item in worker.map(metadata, ids):
            res[item["doi"]] = item
            if time.monotonic()-start > 55:
                log("doi_fetch", done=len(res), total=len(ids))
                start = time.monotonic()
    counts = Counter(str(v["status"]) for v in res.values())
    save(out/"sources.json", res)
    save(out/"coverage.json", dict(catalog=sha256(path), names=digest, sources=sha256(out/"sources.json"),
                                   checked=counts))
    log("verified_sources", counts=counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("spec", "root", "out"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    collect(args.spec, args.root, args.out)
