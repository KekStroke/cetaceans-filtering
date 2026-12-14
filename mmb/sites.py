"""Resolve shared physical station identity before reserving training calendars."""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from .io import log, read, rows, save, sha256, write_rows
from .onc import norm_doi

STATIONS = {
    "ICLISTENHF1353": "1353",
    "ICLISTENHF1266": "1266",
    "ICLISTENHF1253": "1253",
    "ICLISTENHF1293": "1293",
    "JASCOAMARHYDROPHONEE000186": "E000186",
    "NAXYS_HYD_007": "S/N 007",
}


def identify(row, source):
    """A station can host successive instruments, and one serial can move."""
    if not row["records"]:
        return None, "filename absent"
    if len(row["records"]) != 1:
        return None, "ambiguous supplier record"
    value, license_id, lat, lon, depth = row["records"][0]
    key = norm_doi(value)
    doc = source.get(key, {})
    if doc.get("status") != 200 or not doc.get("geoLocations"):
        return None, "unresolved DOI"
    title = doc["titles"][0]["title"]
    match = re.fullmatch(r"(.+) Hydrophone Deployed (\d{4}-\d{2}-\d{2})", title)
    if "Ocean Networks Canada" not in doc["publisher"] or not match:
        return None, "deployment missing"
    intro = doc["descriptions"][0]["description"].split(" was deployed")[0]
    if STATIONS[row["instrument"]] not in intro:
        return None, "instrument conflict"
    if row["utc"][:10] < match[2]:
        return None, "prior to deployment"
    coord = doc["geoLocations"][0]["geoLocationPoint"]
    if (not lat or not lon or not depth or
            abs(float(lat)-float(coord["pointLatitude"])) > 0.0005 or
            abs(float(lon)-float(coord["pointLongitude"])) > 0.0005):
        return None, "location unknown or conflicting"
    if license_id != "CC BY 4.0":
        return None, "verify terms"
    if "-HPF" in row["name"]:
        return None, "processed duplicate"
    return "ONC/"+match[1], None


def check(root, out):
    meta = read(root/"coverage.json")
    if (sha256(root/"sources.json") != meta["sources"] or
            sha256(root/"filenames.jsonl") != meta["names"]):
        raise ValueError("ONC metadata changed")
    source = read(root/"sources.json")
    counts = defaultdict(Counter)
    sites = defaultdict(dict)
    exclusions = []
    for row in rows(root/"filenames.jsonl"):
        station, issue = identify(row, source)
        key = row["instrument"]
        counts[key][issue or station] += 1
        if issue is not None:
            exclusions.append(dict(file=row["name"], reason=issue))
        else:
            sites[key][row["name"]] = station
    status = write_rows(out/"excluded.jsonl", exclusions)
    save(out/"counts.json", counts)
    save(out/"sites.json", dict(catalog=meta["catalog"], sources=meta["sources"], sites=sites, excluded=status))
    log("deployment_sites", named={k: len(sites[k]) for k in counts}, rejected=len(exclusions))
    if set(sites) != set(STATIONS):
        raise ValueError("one or more stations without verified recordings")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    check(args.input, args.output)
