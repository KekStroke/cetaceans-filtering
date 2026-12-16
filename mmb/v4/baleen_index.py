"""Audit provider-defined partitions. Only training annotations can enter a candidate pool."""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from mmb.io import log, read, reserve, rows, save, sha256, write_rows

LABELS = ("18 Hz", "20 Hz", "40 Hz", "A", "B", "D", "Bb")
REFERENCE = {
    "train": dict(zip(LABELS, [1863, 3417, 404, 1062, 3373, 2108, 665])),
    "evaluation": dict(zip(LABELS, [162, 312, 58, 265, 988, 77, 1002])),
}


def source_name(path):
    for part in PurePosixPath(path).parts:
        for key in ("CCES", "OOI", "ONR", "DCLDE", "WAKE", "CTBTO"):
            if key in part.upper():
                return key
    return "unknown"


def file_start(path):
    """Filename clock in UTC. A date alone has no reliable sub-day alignment."""
    name = PurePosixPath(path).name
    for m in re.finditer(r"(?<![0-9])((?:20)?[0-9]{6})(?:[-_]?([0-9]{6}))?(?![0-9])", name):
        s, t = m.groups()
        try:
            d = dt.datetime.strptime(
                s + (t or "000000"), ("%Y" if len(s) == 8 else "%y") + "%m%d%H%M%S"
            )
        except ValueError:
            continue
        if 2000 <= d.year <= 2026:
            return d.replace(tzinfo=dt.timezone.utc), bool(t)
    return None, False


def groups(w):
    when, exact = file_start(w["path"])
    source = source_name(w["path"])
    if when is None:
        return set()
    n = (when + dt.timedelta(seconds=w["seconds"] - 1 / w["hz"])).date() - when.date()
    # If the file lacks a clock, include the additional possible calendar day.
    return {
        source + "/" + (when.date() + dt.timedelta(days=k)).isoformat()
        for k in range(n.days + 1 + int(not exact))
    }


def clock_overlap(train, evaluation):
    """Compare absolute WAV intervals on candidate shared provider dates."""
    cross = defaultdict(list)
    for w in evaluation:
        for d in groups(w):
            cross[d].append(w)
    matches = {}
    for t in train:
        a, exact = file_start(t["path"])
        if not exact or t["path"].casefold().endswith(".x.wav"):
            continue
        x = a + dt.timedelta(seconds=t["seconds"])
        for day in groups(t):
            for u in cross[day]:
                b, exact = file_start(u["path"])
                if not exact or u["path"].casefold().endswith(".x.wav"):
                    continue
                y = b + dt.timedelta(seconds=u["seconds"])
                overlap = (min(x, y) - max(a, b)).total_seconds()
                if overlap <= 0:
                    continue

                def instrument(path):
                    v = PurePosixPath(path).name
                    m = re.match(
                        r"^(SP_[0-9]+|HYD[BD]BA10[56]OOI|H11S[0-9]+|CINMS[0-9]+B_d[0-9]+|[0-9]{10}\.)",
                        v,
                    )
                    return m[1].replace("HYDDBA", "HYDBBA") if m else None

                device = instrument(t["path"])
                matches[(t["path"], u["path"])] = dict(
                    source=source_name(t["path"]),
                    start=max(a, b).isoformat(),
                    seconds=overlap,
                    same_instrument=bool(device and device == instrument(u["path"])),
                    train=t["path"],
                    evaluation=u["path"],
                )
    return sorted(matches.values(), key=lambda x: (x["start"], x["train"], x["evaluation"]))


def normalize(label):
    s = re.sub(r"\s+", "", label).casefold()
    return {
        label_name.replace(" ", "").casefold(): label_name for label_name in (*LABELS, "40-80 Hz")
    }.get(s)


def match(table, fields, by_name):
    raw = PurePosixPath(fields.get("Begin File", "").replace("\\", "/")).name
    hits = by_name.get(raw, [])
    same = [w for w in hits if PurePosixPath(w["path"]).parent == PurePosixPath(table).parent]
    if len(same) == 1:
        return same[0]
    if len(hits) != 1:
        raise ValueError("missing_file" if not hits else "ambiguous_file")
    if source_name(hits[0]["path"]) != source_name(table):
        raise ValueError("wrong_collection")
    return hits[0]


def align(table, fields, w):
    label = normalize(fields.get("Annotation", ""))
    if label is None:
        raise ValueError("label")
    if w["channels"] != 1 or fields.get("Channel") != "1":
        raise ValueError("channel")
    if w["peak"] <= 0:
        raise ValueError("silent")
    try:
        begin, end, offset, low, high = [
            float(fields[k])
            for k in (
                "Begin Time (s)",
                "End Time (s)",
                "File Offset (s)",
                "Low Freq (Hz)",
                "High Freq (Hz)",
            )
        ]
    except (KeyError, ValueError):
        raise ValueError("non_numeric") from None
    if not all(map(math.isfinite, (begin, end, offset, low, high))):
        raise ValueError("non_finite")
    duration = end - begin
    hz = w["hz"]
    if not 0 <= low < high <= hz / 2 + 1e-6:
        raise ValueError("band")
    if duration <= 0 or offset < 0 or begin < 0:
        raise ValueError("invalid_time")
    # One-sample tolerance for rounding in text. Never jump into another file.
    if offset >= w["seconds"] or offset + duration > w["seconds"] + 1 / hz:
        raise ValueError("boundary")
    start, stop = (
        int(math.floor(offset * hz)),
        min(w["frames"], int(math.ceil((offset + duration) * hz))),
    )
    if stop <= start:
        raise ValueError("empty")
    source = source_name(w["path"])
    if source == "unknown":
        raise ValueError("unknown_source")
    if source == "CTBTO" and label != "Bb":
        raise ValueError("outside_partial_labels")
    return dict(
        label=label,
        raw_label=fields["Annotation"],
        source=source,
        file=w["path"],
        pcm=w["pcm"],
        hz=hz,
        start_frame=start,
        end_frame=stop,
        low=low,
        high=high,
        table=table,
        selection=fields.get("Selection"),
        seconds=offset,
        span=round(duration, 9),
        groups=sorted(groups(w)),
    )


def union_seconds(records):
    seen = defaultdict(list)
    for r in records:
        seen[(r["pcm"], r["hz"])].append((r["start_frame"], r["end_frame"]))
    total = 0.0
    for (_, hz), intervals in seen.items():
        prev = 0
        for start, end in sorted(intervals):
            total += max(0, end - max(start, prev)) / hz
            prev = max(end, prev)
    return total


def audit(role, waves, marks, blocked_pcm, blocked_days):
    by_name = defaultdict(list)
    for w in waves:
        by_name[PurePosixPath(w["path"]).name].append(w)
    counts = Counter()
    tables = defaultdict(Counter)
    raw = Counter()
    views = Counter()
    changes = Counter()
    errors = []
    data = []
    identifiers = set()
    split_risks = Counter()
    for i, m in enumerate(marks):
        fields = m["fields"]
        label = fields.get("Annotation", "")
        normalized = normalize(label) or "unknown:" + label
        raw[label] += 1
        views[fields.get("View", "")] += 1
        tables[m["path"]][normalized] += 1
        old = fields.get("Original_Annotation", "")
        changes["omitted" if not old else "same" if old == label else "edited"] += 1
        counts[normalized] += 1
        try:
            w = match(m["path"], fields, by_name)
            row = align(m["path"], fields, w)
            k = (
                row["pcm"],
                row["hz"],
                row["start_frame"],
                row["end_frame"],
                row["label"],
                row["low"],
                row["high"],
            )
            if k in identifiers:
                raise ValueError("duplicate_box")
            identifiers.add(k)
            reasons = []
            if row["pcm"] in blocked_pcm:
                reasons.append("heldout_pcm")
            if not row["groups"]:
                reasons.append("unknown_day")
            if set(row["groups"]) & blocked_days:
                reasons.append("shared_source_day")
            split_risks.update(reasons)
            data.append(
                dict(
                    **row, role=role, train_candidate=role == "train" and not reasons, flags=reasons
                )
            )
        except ValueError as e:
            errors.append(
                dict(
                    row=i,
                    reason=str(e),
                    table=m["path"],
                    selection=fields.get("Selection"),
                    file=fields.get("Begin File"),
                )
            )
    pool = [r for r in data if r["train_candidate"]]
    summary_source = Counter()
    for r in marks:
        summary_source[source_name(r["path"])] += 1
    stats = dict(
        sources_raw=dict(summary_source),
        tables=dict(tables),
        raw=dict(raw),
        views=dict(views),
        original=dict(changes),
        released=REFERENCE[role],
        observed=dict(counts),
        matches_reference=counts == Counter(REFERENCE[role]),
        aligned=len(data),
        rejected=len(errors),
        reasons=dict(Counter(r["reason"] for r in errors)),
        sources=dict(Counter(r["source"] for r in data)),
        valid_by_label=dict(Counter(r["label"] for r in data)),
        by_source={
            s: dict(Counter(r["label"] for r in data if r["source"] == s))
            for s in sorted({r["source"] for r in data})
        },
        unique_files=len({r["pcm"] for r in data}),
        union_seconds=union_seconds(data),
        sum_seconds=sum(r["span"] for r in data),
        issues=dict(split_risks),
        proposed_train=len(pool),
        proposed_by_label=dict(Counter(r["label"] for r in pool)),
        proposed_seconds=union_seconds(pool),
        unknown_dates=sum(not groups(w) for w in waves),
        multiple_copies=len(waves) - len({r["pcm"] for r in waves}),
        source_days=len({d for w in waves for d in groups(w)}),
    )
    if len(data) + len(errors) != sum(counts.values()):
        raise ValueError("accounting")
    return data, errors, pool, stats


def verified_inputs(root):
    receipt = read(root / "verified.json")
    if receipt["inventory"] != sha256(root / "inventory.json"):
        raise ValueError("changed inventory")
    inv = read(root / "inventory.json")
    if receipt["errors"] or inv["version"] != 469775:
        raise ValueError("incomplete source")
    values = {}
    for role in ("train", "evaluation"):
        info = inv["partitions"][role]
        values[role] = {}
        for k in ("waves", "marks"):
            p = root / (role + "_" + k + ".jsonl")
            if sha256(p) != info["receipts"][k]:
                raise ValueError("changed table")
            items = list(rows(p))
            if len(items) != info["waves" if k == "waves" else "annotations"]:
                raise ValueError("truncated table")
            values[role][k] = items
    return values, receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path)
    root = parser.parse_args().inventory
    out = Path(os.environ["MMB_OUT"])
    reserve(out, 80 << 20)
    values, receipt = verified_inputs(root)
    pcm, days = {}, {}
    for role, records in values.items():
        pcm[role] = {w["pcm"] for w in records["waves"]}
        days[role] = {d for w in records["waves"] for d in groups(w)}
    summary = dict(
        inventory=receipt["inventory"],
        same_pcm=len(pcm["train"] & pcm["evaluation"]),
        same_source_days=sorted(days["train"] & days["evaluation"]),
        partitions={},
    )
    overlap = clock_overlap(values["train"]["waves"], values["evaluation"]["waves"])
    summary.update(
        clock_pairs=len(overlap),
        same_device_pairs=sum(r["same_instrument"] for r in overlap),
        overlap_digest=write_rows(out / "clock_overlap.jsonl", overlap),
    )
    for role, records in values.items():
        other = "train" if role == "evaluation" else "evaluation"
        data, errors, pool, stats = audit(
            role, **records, blocked_pcm=pcm[other], blocked_days=days[other]
        )
        if not data or (role == "evaluation" and pool):
            raise ValueError("partition error")
        hashes = {
            k: write_rows(out / (role + "_" + k + ".jsonl"), v)
            for k, v in (("aligned", data), ("errors", errors))
        }
        if role == "train":
            hashes["candidates"] = write_rows(out / "train_candidates.jsonl", pool)
        summary["partitions"][role] = dict(stats, receipts=hashes)
        log("indexed", name=role, n=len(data), errors=len(errors), candidates=len(pool))
    save(out / "alignment.json", summary)
    save(
        out / "verified.json",
        dict(sha256=sha256(out / "alignment.json"), source=receipt["archive_sha"]),
    )


if __name__ == "__main__":
    main()
