"""Admit complete, independent returns and report agreement without changing any labels."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from collections import Counter
from pathlib import Path

import numpy as np

from .io import log, read, rows, save, sha256
from .listening import FIELDS, SIZES


def answers(folder, receipt, reader, path):
    task = receipt["task"]
    keyfile = folder/f"join_{reader}.jsonl"
    if receipt["readers"][reader] != sha256(keyfile) or path.stat().st_size > 1_000_000:
        raise ValueError("unknown packet or oversized answers")
    entries = list(rows(keyfile))
    if len(entries) != receipt["count"] or receipt["count"] != SIZES[task]:
        raise ValueError("wrong answer count")
    links = {r["id"]: r for r in entries}
    accepted = {}
    if len(links) != len(entries):
        raise ValueError("repeated answer key")
    for i, r in enumerate(rows(path), 1):
        if set(r) != {"reader", "packet", "id", *FIELDS[task]}:
            raise ValueError(f"unknown answer format at row {i}")
        k = links.get(r["id"])
        if (not k or reader != r["reader"] or reader != k["reader"] or
                k["packet"] != r["packet"] or k["alias"] in accepted):
            raise ValueError(f"submission mismatch at row {i}")
        for field in FIELDS[task]:
            v = r[field]
            if field == "direct_pulse_sample":
                if v is None and r["uncertain"] is True:
                    continue
                if type(v) is not int or not 0 <= v < k["n"]:
                    raise ValueError(f"invalid or missing coordinate at row {i}")
            elif type(v) is not bool:
                raise ValueError(f"unfinished response at row {i}")
        accepted[k["alias"]] = (r, k)
    if len(accepted) != len(entries):
        raise ValueError("incomplete submission")
    return accepted


def proportion(a, b):
    counts = Counter(zip(a, b))
    n = len(a)
    if n != len(b) or not n:
        raise ValueError("empty or unequal samples")
    common = (counts[True, True]+counts[False, False])/n
    x, y = sum(a)/n, sum(b)/n
    chance = x*y+(1-x)*(1-y)
    kappa = None if chance == 1 else (common-chance)/(1-chance)
    return dict(n=n, A=x, B=y, both_yes=counts[True, True], both_no=counts[False, False],
                agreement=common, kappa=kappa)


def timing(pairs):
    differences, certain = [], []
    for a, b, rate in pairs:
        if None in (a["direct_pulse_sample"], b["direct_pulse_sample"]):
            continue
        err = abs(a["direct_pulse_sample"] - b["direct_pulse_sample"])*1000/rate
        differences.append(err)
        if not (a["uncertain"] or b["uncertain"]):
            certain.append(err)

    def summary(x):
        return dict(paired=len(x), missing_or_excluded=len(pairs)-len(x),
                    median_ms=float(np.median(x)) if x else None,
                    p90_ms=float(np.percentile(x, 90)) if x else None,
                    within_2_5_ms=sum(v <= 2.5 for v in x)/len(x) if x else None)

    return dict(n=len(pairs), paired_coordinates=summary(differences), both_certain=summary(certain),
                uncertainty=proportion(*[[r[j]["uncertain"] for r in pairs] for j in (0, 1)]))


def scene(pairs, release):
    receipt = read(release/"acceptance.json")
    if (receipt["listener_key_sha"] != sha256(release/"listener_key.jsonl") or
            receipt["parents_sha"] != sha256(release/"parents.tsv")):
        raise ValueError("private mapping changed")
    with (release/"parents.tsv").open(encoding="utf-8") as f:
        dates = {r["parent_id"]: dt.datetime.fromisoformat(r["utc"]) for r in csv.DictReader(f, delimiter="\t")}
    info = {r["id"]: r for r in rows(release/"listener_key.jsonl")}
    if (set(info) != set(pairs) or any(v["split"] != "train" or pairs[k][3] != v["sha256"]
                                       for k, v in info.items())):
        raise ValueError("not the frozen train-only sample")
    families = Counter(v["family"] for v in info.values())
    if len(families) != 5 or set(families.values()) != {50}:
        raise ValueError("wrong family balance")
    result = {}
    for family in [*sorted(families), "all"]:
        subset = {k: v for k, v in info.items() if family == "all" or v["family"] == family}
        calendar = {(dates[r["parent_id"]]+dt.timedelta(seconds=r["start_sample_32k"]/32000)).date()
                    for r in subset.values()}
        result[family] = dict(dates=len(calendar), n=len(subset),
                              tags={field:proportion(*[[pairs[k][j][field] for k in subset] for j in (0, 1)])
                                    for field in FIELDS["ssl"]})
    return result


def score(folder, a, b, dest, release=None):
    receipt = read(folder/"handoff.json")
    before = {who:sha256(path) for who, path in zip("AB", [a, b])}
    accepted = [answers(folder, receipt, who, path) for who, path in zip("AB", [a, b])]
    if set(accepted[0]) != set(accepted[1]):
        raise ValueError("unpaired submissions")
    joint = {}
    for k in sorted(accepted[0]):
        (left, j), (right, t) = (r[k] for r in accepted)
        if any(j[f] != t[f] for f in ("rate", "n", "wav")):
            raise ValueError("different stimuli")
        joint[k] = left, right, j["rate"], j["wav"]
    if before != {who:sha256(path) for who, path in zip("AB", [a, b])}:
        raise ValueError("answers changed while reading")
    if receipt["task"] == "clicks":
        result = timing([r[:3] for r in joint.values()])
    else:
        result = scene(joint, release)
    save(dest, dict(task=receipt["task"], returns=before, handoff=sha256(folder/"handoff.json"),
                    n=len(joint), agreement=result))
    log("paired_readings", task=receipt["task"], n=len(joint))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("private", "reader_a", "reader_b", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--release", type=Path)
    args = p.parse_args()
    score(args.private, args.reader_a, args.reader_b, args.output, args.release)
