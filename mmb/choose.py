"""Deterministic, grouped window selection on the physical parent clock."""
from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict, deque

from .collection import node, stem
from .io import key, read, rows
from .master import RATE, WINDOW, inventory, source

LIMIT = 7200
STRIDE_US = 2_500_000


def group(station, day):
    return f"{station}/{day}"


def location(s, item):
    if s["family"] != "DORI-ONC":
        return node(s)
    return s["sites"].get(item["name"].rsplit("/", 1)[-1])


def dori_calendar(s, root):
    """Use verified deployments, since a single recorder can move between sites."""
    hdr = root/"headers"/(stem(s)+".jsonl")
    if not hdr.exists() or read(hdr.with_suffix(".summary"))["errors"]:
        raise ValueError("missing header coverage")
    meta = {r["name"]: r for r in rows(hdr)}
    weights = Counter()
    for r in inventory(s, root/"inventory"):
        station = location(s, r)
        if station is None:
            continue
        stamp = dt.datetime.fromisoformat(r["utc"])
        for d, _, a, b in split_blocks(stamp, capacity(r, s, meta)):
            if s["utc_from_inclusive"] <= d < s["utc_until_exclusive"]:
                weights[station, d] += b-a
    return weights


def validation_days(data, root):
    """All node/day reservations are made before constructing training queues."""
    reserved = defaultdict(set)
    for s in data:
        if s["family"] == "DORI-ONC":
            eligible = dori_calendar(s, root)
            ranked = sorted(eligible, key=lambda pair: (key("MMB21", "val", group(*pair)), pair))
            n = 0
            chosen_dates = set()
            for station, day in ranked:
                if day in chosen_dates and len(chosen_dates) < 2:
                    continue
                reserved[station].add(day)
                chosen_dates.add(day)
                n += min(LIMIT, eligible[station, day])
                if len(chosen_dates) >= 2 and n >= s["validation"]:
                    break
            if n < s["validation"] or len(chosen_dates) < 2:
                raise ValueError("insufficient verified deployment coverage")
            continue
        path = root / "inventory" / (stem(s) + ".jsonl.receipt")
        dates = read(path)["days"]
        station = node(s)
        order = sorted(dates, key=lambda d: (key("MMB21", "val", group(station, d)), d))
        if len(order) < 3:
            raise ValueError("insufficient dates")
        weights = {day: LIMIT for day in dates}
        path = root / "headers" / (stem(s) + ".jsonl")
        if path.exists():
            meta = {v["name"]: v for v in rows(path)}
            weights = Counter()
            for item in inventory(s, root/"inventory"):
                hdr = meta.get(item["name"])
                if hdr:
                    weights[item["utc"][:10]] += (hdr["frames"] * RATE // hdr["hz"]) // WINDOW
        chosen = []
        for day in order:
            if not weights[day]:
                continue
            chosen.append(day)
            if len(chosen) >= 2 and sum(min(LIMIT, weights[d]) for d in chosen) >= s["validation"]:
                break
        if len(chosen) < 2 or sum(weights[d] for d in chosen) < s["validation"]:
            raise ValueError("insufficient validation hours")
        reserved[station].update(chosen)
    return {k: sorted(v) for k, v in reserved.items()}


def buffer_dates(dates):
    return {(dt.date.fromisoformat(d) + dt.timedelta(days=i)).isoformat()
            for d in dates for i in (-1, 0, 1)}


def split_blocks(stamp, count):
    """First legal window in every UTC hour, including a partial first hour."""
    start = 0
    while start < count:
        at = stamp + dt.timedelta(microseconds=start * STRIDE_US)
        hour = at.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
        delta = hour - stamp
        stop = min(count, ((delta.days*86400+delta.seconds)*1_000_000+delta.microseconds+STRIDE_US-1)//STRIDE_US)
        yield at.date().isoformat(), at.hour//6, start, stop
        start = stop


def capacity(item, s, headers):
    if headers is not None:
        h = headers[item["name"]]
        fs = h["hz"]
        if (h["revision"] != item["revision"] or not h["frames"]
                or fs not in map(int, s["observed_rate_hz"].split(",")) or h["bits"] not in (16, 24)
                or h["channels"] <= int(s["source_channel_0based"])):
            return 0
        return ((h["frames"]*RATE+fs-1)//fs)//WINDOW
    if s["family"] == "MBARI Pacific Sound":
        # The header length varies slightly. Reconcile every selected WAV after decode.
        return max(1, round(item["bytes"] / (256000*3*2.5)))
    if s["family"] == "Orcasound":
        # STREAMINFO has no total. Do not commit these provisional counts.
        return 12
    raise ValueError("verified FLAC headers required")


def blocks(s, root, reserved, role, actual, invalid):
    code = s["stratum"]
    buffers = {station: buffer_dates(dates) for station, dates in reserved.items()}
    headers = None
    if s["family"].startswith(("NOAA", "BOEM", "DORI")):
        path = root/"headers"/(stem(s)+".jsonl")
        if not path.exists() or read(path.with_suffix(".summary"))["errors"]:
            raise ValueError("headers not complete " + code)
        headers = {v["name"]: v for v in rows(path)}
    pools = defaultdict(list)
    for r in inventory(s, root/"inventory"):
        station = location(s, r)
        if station is None:
            continue
        dates = reserved.get(station, ())
        embargo = buffers.get(station, ())
        when = dt.datetime.fromisoformat(r["utc"])
        day = r["utc"][:10]
        if role == "train" and day in embargo:
            continue
        pid = key(source(s, r), r["revision"], s["source_channel_0based"])
        if pid in invalid:
            continue
        count = actual.get(pid, capacity(r, s, headers))
        if not count:
            continue
        last = (when + dt.timedelta(microseconds=STRIDE_US*count-1)).date().isoformat()
        if headers:
            hdr = headers[r["name"]]
            last = (when + dt.timedelta(microseconds=(hdr["frames"]*1_000_000-1)//hdr["hz"])).date().isoformat()
        if role == "train" and last in embargo:
            continue
        for d, quarter, start, stop in split_blocks(when, count):
            if not s["utc_from_inclusive"] <= d < s["utc_until_exclusive"]:
                continue
            if role == "validation" and d not in dates:
                continue
            rank = key("MMB21", "block", role, code, pid, start*WINDOW)
            pools[(d, quarter)].append((rank, pid, start, stop, r))
    return pools


def balanced(total, available):
    """One round-robin allocation per role; validation caps include remainder."""
    order = sorted(available, key=lambda g: (key("MMB21", "val", g), g))
    if len({g.rsplit("/", 1)[1] for g in order}) < 2:
        raise ValueError("fewer than two validation dates")
    targets = Counter()
    while total:
        before = total
        for d in order:
            if targets[d] < min(available[d], LIMIT):
                targets[d] += 1
                total -= 1
            if not total:
                break
        if before == total:
            raise ValueError(f"validation deficit {total}")
    return targets


def choose(s, pools, role, verified=None):
    """Return the deterministic next set. Rebuild if actual short files differ."""
    code = s["stratum"]
    remaining = s[role]
    available = Counter()
    order = {}
    dates = {}
    for q in range(4):
        days = [d for d, k in pools if k == q]
        dates[q] = deque(sorted(days, key=lambda d: (key("MMB21", "date", role, code, d), d)))
        for d in days:
            order[d, q] = deque(sorted(pools[d, q], key=lambda a: a[:3]))
            for _, _, first, last, row in pools[d, q]:
                available[group(location(s, row), d)] += last-first
    targets = (balanced(remaining, available)
               if role == "validation" else {d: LIMIT for d in available})
    selected = {}
    while remaining:
        before = remaining
        for q in range(4):
            while dates[q]:
                d = dates[q].popleft()
                if not order[d, q]:
                    continue
                _, pid, first, stop, item = order[d, q].popleft()
                gid = group(location(s, item), d)
                n = min(stop-first, remaining, targets[gid])
                if verified is not None and pid in verified:
                    n = min(n, max(0, verified[pid]-first))
                if n == 0:
                    if order[d, q]:
                        dates[q].appendleft(d)
                    continue
                starts = range(first, stop)
                if n != stop-first:
                    starts = sorted(starts, key=lambda j: (key("MMB21", "window", role, code, pid, j*WINDOW), j))[:n]
                obj = selected.setdefault(pid, dict(row=item, group_id=gid, split=role, starts=[]))
                obj["starts"].extend(sorted(j * WINDOW for j in starts))
                targets[gid] -= n
                remaining -= n
                if order[d, q]:
                    dates[q].append(d)
                break
            if not remaining:
                break
        if before == remaining:
            raise ValueError(f"insufficient {role} windows: {remaining}")
    return selected
