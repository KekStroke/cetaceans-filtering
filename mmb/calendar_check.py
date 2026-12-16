"""Audit physical intervals across all closed strata before freezing any split."""
from __future__ import annotations

import argparse
import datetime as dt
import re
from collections import Counter, defaultdict
from pathlib import Path

from .collection import node, plan, stem
from .io import key, log, read, rows, save, sha256, write_rows

SIZE = 80000
DELTA = dt.timedelta(seconds=2.5)
LIMIT = 7200


class Union:
    """Link both UTC dates of a selected recording spanning midnight."""
    def __init__(self):
        self.ids = {}

    def root(self, k):
        v = self.ids.setdefault(k, k)
        while v != self.ids[v]:
            v = self.ids[v]
        self.ids[k] = v
        return v

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.ids[max(a, b)] = min(a, b)


def dates(rec):
    # Python 3.10 accepts only three or six fractional digits and no Z suffix.
    stamp = rec["utc"]
    if stamp.endswith("Z"):
        stamp = stamp[:-1] + "+00:00"
    stamp = re.sub(r"(:\d{2}:\d{2}\.)(\d{1,6})(?=$|[+-])",
                   lambda m: m[1] + m[2].ljust(6, "0"), stamp)
    start = dt.datetime.fromisoformat(stamp)
    if start.tzinfo is not None and start.utcoffset() != dt.timedelta():
        raise ValueError("UTC required")
    start = start.replace(tzinfo=None)
    usec = (rec["source_frames"] * 1_000_000 - 1) // rec["source_header_hz"]
    end = start + dt.timedelta(microseconds=usec)
    return start, [start.date() + dt.timedelta(days=i) for i in range((end.date()-start.date()).days+1)]


def gid(station, day):
    return station + "/" + day.isoformat()


def check_identity(r, s, split, root):
    p = r["parent_id"]
    suffix = r.get("revision_dir", "")
    if suffix and (not suffix.startswith("_refill_") or len(suffix) != 20
                   or set(suffix[8:]) - set("0123456789abcdef")):
        raise ValueError("invalid refill path")
    expected = root/"audio"/(stem(s)+suffix)/p[:2]/(p+".flac")
    if (not r["revision"] or key(r["source_uri"], r["revision"], r["channel"]) != p
            or r["family"] != s["family"] or r["stratum"] != s["stratum"]
            or r["recorder"] != s["recorder_id"] or r["hydrophone"] != s["hydrophone"]
            or (s["family"] != "DORI-ONC" and r["node"] != node(s))
            or r["channel"] != int(s["source_channel_0based"])
            or r["channel"] >= r["source_channels"] or r["source_valid_bits"] not in (16, 24)
            or r["source_header_hz"] not in map(int, s["observed_rate_hz"].split(","))
            or r["master_hz"] != 32000 or r["master_subtype"] != "PCM_24"
            or r["split"] != split or Path(r["master_path"]) != expected or expected.is_symlink()
            or expected.stat().st_size != r["master_bytes"] or not r["starts"]):
        raise ValueError(f"identity error {p} ({s['stratum']})")
    fs = r["source_header_hz"]
    if abs(r["parent_n_samples_32k"] - r["source_frames"] * 32000 / fs) >= 1:
        raise ValueError("duration mismatch " + p)
    a, b = r["block_start_sample_32k"], r["block_stop_sample_32k"]
    n = r["parent_n_samples_32k"]
    if not (0 <= a < b <= n and a <= max(0, min(r["starts"])-512)
            and b >= min(n, max(r["starts"])+SIZE+512)):
        raise ValueError("insufficient context " + p)


def physical_intervals(records, spec):
    """Count an interval once even if two file boundaries differ by microseconds."""
    union, schedule, by_date = Union(), defaultdict(list), defaultdict(list)
    issues = []
    for p, r in records.items():
        s = spec[r["stratum"]]
        station = r["node"]
        t, days = dates(r)
        for day in days:
            union.join(gid(station, days[0]), gid(station, day))
            by_date[station, day].append(p)
        first = dt.datetime.fromisoformat(s["utc_from_inclusive"])
        until = dt.datetime.fromisoformat(s["utc_until_exclusive"])
        for pos in r["starts"]:
            at = t + DELTA*(pos//SIZE)
            if (pos % SIZE or not 0 <= pos <= r["parent_n_samples_32k"]-SIZE
                    or at < first or at+DELTA > until):
                issues.append(dict(reason="bounds", parent=p, start=pos))
            schedule[station].append((at, r["family"], s["stratum"], p, pos))
    for station, windows in schedule.items():
        windows.sort()
        for left, right in zip(windows, windows[1:]):
            end = left[0]+DELTA
            if right[0] < end:
                a, b = sorted((left, right), key=lambda u: u[1:])
                issues.append(dict(reason="same_physical_interval", retained=a[3], parent=b[3],
                                   left=a[4], start=b[4], seconds=(end-right[0]).total_seconds()))
    groups = {}
    for (station, day), parents in by_date.items():
        code = union.root(gid(station, day))
        for p in parents:
            groups[p] = code
        if any(records[p]["split"] == "validation" for p in parents):
            for i in (-1, 0, 1):
                for p in by_date.get((station, day + dt.timedelta(days=i)), ()):
                    if records[p]["split"] == "train":
                        issues.append(dict(reason="embargo", day=day.isoformat(), parent=p))
    exposure = Counter()
    roles, support = defaultdict(set), defaultdict(set)
    for p, g in groups.items():
        r = records[p]
        exposure[g] += len(r["starts"])
        roles[g].add(r["split"])
        if r["split"] == "validation":
            support[r["stratum"]].add(g)
    for g, size in exposure.items():
        if size > LIMIT or len(roles[g]) != 1:
            issues.append(dict(reason="group_limit_or_role", group=g, windows=size))
    for k, sets in support.items():
        if len(sets) < 2:
            issues.append(dict(reason="validation_support", stratum=k))
    return groups, exposure, issues


def audit(specs, root, partial=False):
    records, identities = {}, {}
    stats, issues, hashes = [], [], {}
    for s in specs:
        path = root/"provisional"/stem(s)
        if not (path/"verified-counts.json").exists() and partial:
            continue
        proof = read(path/"verified-counts.json")
        counts, seen = Counter(), Counter()
        for split in ("validation", "train"):
            source = path/(split+".jsonl")
            before = sha256(source)
            for r in rows(source):
                p = r["parent_id"]
                check_identity(r, s, split, root)
                if p in records:
                    raise ValueError("duplicated parent " + p)
                for k in ("source_sha256", "source_pcm_sha256", "full_master_pcm", "master_pcm_sha256"):
                    v = r[k]
                    if len(bytes.fromhex(v)) != 32:
                        raise ValueError(k)
                    other = identities.setdefault((k, v), p)
                    if p != other:
                        issues.append(dict(reason=k, retained=other, parent=p))
                records[p] = r
                counts[split] += len(r["starts"])
                seen[split] += 1
            if sha256(source) != before:
                raise IOError("manifest changed " + str(source))
            hashes[str(source.relative_to(root))] = before
            if counts[split] != s[split] or counts[split] != proof["roles"][split]:
                raise ValueError(s["stratum"] + " quota")
        stats.append(dict(stratum=s["stratum"], windows=counts, parents=seen))
    groups, exposure, conflicts = physical_intervals(records, {s["stratum"]: s for s in specs})
    issues.extend(conflicts)
    report = dict(rows=stats, groups=len(exposure), max_group=max(exposure.values(), default=0),
                  total=sum(exposure.values()), hashes=hashes, parents=len(records),
                  issues=Counter(r["reason"] for r in issues), accepted=len(stats) == 56 and not issues)
    return report, records, groups, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--partial", action="store_true")
    opt = ap.parse_args()
    report, records, groups, issues = audit(plan(opt.plan), opt.root, opt.partial)
    report["issues_sha"] = write_rows(opt.out/"issues.jsonl", issues)
    report["links"] = write_rows(opt.out/"links.jsonl",
                                 (dict(parent=p, group=g) for p, g in sorted(groups.items())))
    save(opt.out/"calendar.json", report)
    log("checked", parents=len(records), windows=report["total"], issues=report["issues"])
    if not opt.partial and not report["accepted"]:
        raise ValueError("unresolved calendar issues")


if __name__ == "__main__":
    main()
