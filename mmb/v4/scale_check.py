"""Recheck 16 kHz legacy material against the full frozen fingerprint bank.

Working audio, fingerprints and PCM sets are node-local. Only admissible
whole source records with an explicit list of selected windows are exported.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from mmb import verify
from mmb.bandwidth import convert
from mmb.fingerprint import DTYPE, RATE, landmarks
from mmb.io import log, read, reserve, save, sha256, write_rows

from .scale_source import (
    CAP,
    HZ,
    UNIT,
    checked,
    days,
    inventory,
    order,
    stream,
)

GIB = 2**30
HOUR = 720


def local():
    return Path(os.environ["TMPDIR"]) / "scale"


def stamp(row, r, frame):
    if row["family"] == "dori_onc":
        z = dt.datetime.fromisoformat(r["source"]["recording_start_utc"].replace("Z", "+00:00"))
        base = int(round(z.timestamp() * HZ))
        return base + frame
    return (
        int(dt.datetime.fromisoformat(row["day"]).replace(tzinfo=dt.timezone.utc).timestamp()) * HZ
        + frame
    )


def acoustic_index(path, index, expected_pcm):
    hmax = 0
    fp_path = path.with_suffix(".bin")
    check = hashlib.sha256(b"16000:1:int16le\n")
    with sf.SoundFile(path) as src, fp_path.open("wb") as f:
        for a in range(0, len(src), 120 * HZ):
            lo = max(0, a - HZ)
            b = min(len(src), a + 120 * HZ)
            src.seek(lo)
            pcm = src.read(min(len(src), b + HZ) - lo, dtype="int16")
            check.update(pcm[a - lo : b - lo])
            x = pcm.astype(np.float32) / np.float32(32768.0)
            fp = landmarks(convert(x, HZ, RATE))
            fp["at"] += lo // 2
            fp = fp[(fp["at"] >= a // 2) & (fp["at"] < b // 2)]
            fp["file"] = index
            f.write(fp)
            hmax += len(fp)
    if check.hexdigest() != expected_pcm or not hmax:
        raise ValueError("FLAC validation")
    return hmax


def emit(index, row):
    r = checked(row)
    path = local() / (row["id"] + ".flac")
    n = 0
    valid = []
    hashes = []
    starts = []
    # Legacy whole-PCM hashes include an explicit format header; segment hashes do not.
    seen = hashlib.sha256(b"16000:1:int16le\n")

    def batches():
        seq = []
        for segment, x in stream(row, r):
            seq.append((segment, x))
            if len(seq) == 24:
                yield seq
                seq = []
        if seq:
            yield seq

    with sf.SoundFile(
        path, mode="w", samplerate=HZ, channels=1, format="FLAC", subtype="PCM_16"
    ) as w:
        for batch in batches():
            matrix = np.stack([a for _, a in batch])
            seen.update(matrix)
            blocks = matrix.reshape(-1, 2, UNIT // 2)
            good = np.all(np.ptp(blocks.astype(np.int32), axis=2) > 0, axis=1)
            good &= (matrix.max(1) < 32767) & (matrix.min(1) > -32768)
            for j, (s, x) in enumerate(batch):
                if good[j]:
                    valid.append(n + j)
                    hashes.append(tuple(hashlib.sha256(part).digest() for part in blocks[j]))
                starts.append(s["start_frame"])
            n += len(batch)
            w.write(matrix.ravel())
    if n != row["n"]:
        raise ValueError("parent duration")
    if (
        r["decoded_frames"] == r["selected_frames"]
        and starts == list(range(0, n * UNIT, UNIT))
        and r["normalized_pcm_sha256"] != seen.hexdigest()
    ):
        raise ValueError("complete PCM hash")
    if starts[-1] + UNIT > r["decoded_frames"]:
        raise ValueError("segment outside source")
    hmax = acoustic_index(path, index, seen.hexdigest())
    base = stamp(row, r, 0)
    meta = dict(
        row,
        source_sha=r["qualified_hash"],
        digest_scope="full" if r["source_sha256"] else "WAV_prefix",
        normalized=r["normalized_pcm_sha256"],
        receipt_hash=sha256(Path(row["receipt"])),
        configuration=r["configuration_sha256"],
        tar_hash=r["tar_sha256"],
        pcm=seen.hexdigest(),
        native=int(r["native"]["sample_rate"]),
        channel_count=r["native"]["channels"],
        bytes=path.stat().st_size,
        packed_sha=sha256(path),
        first_frame=base,
        starts=starts,
        anchors=hmax,
        eligible=len(valid),
    )
    return meta, valid, hashes


def scan(arg):
    i, row = arg
    try:
        return emit(i, row)
    except (ValueError, OSError, RuntimeError, KeyError) as e:
        return (
            dict(id=row["id"], family=row["family"], reason=type(e).__name__ + ": " + str(e)[:140]),
            None,
            None,
        )


def gather(items, out, workers):
    first = tick = time.monotonic()
    accepted = []
    errors = []
    seen = set()
    counter = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for j, (r, valid, hashes) in enumerate(pool.map(scan, enumerate(items)), 1):
            if valid is None:
                errors.append(r)
                if len(errors) <= 5:
                    log("scale_reject", rejection=r)
                if len(errors) > max(20, j * 0.1):
                    save(out / "rejections.json", errors)
                    raise ValueError("unexpected verification failure rate")
            else:
                # The leading slot in this file is a proposal ordinal. Remap it
                # when concatenating only eligible parents for the overlap check.
                chosen = []
                for slot, (a, b) in zip(valid, hashes):
                    if a in seen or b in seen or a == b:
                        continue
                    seen.update((a, b))
                    chosen.append(slot)
                if chosen:
                    accepted.append(dict(r, slots=chosen))
                    counter[r["family"]] += len(chosen)
                else:
                    errors.append(dict(id=r["id"], family=r["family"], reason="zero usable slots"))
            if j == 1 or time.monotonic() - tick > 55:
                tick = time.monotonic()
                log(
                    "scale_scan",
                    done=j,
                    total=len(items),
                    slots=counter,
                    seconds=tick - first,
                    errors=len(errors),
                    scratch=reserve(local(), 8 * GIB),
                )
    save(out / "rejections.json", errors)
    save(
        out / "scan.json",
        dict(
            slots=counter,
            excluded=len(errors),
            checked=len(accepted),
            hours={k: v / HOUR for k, v in counter.items()},
            unique_halves=len(seen),
            native=Counter(r["native"] for r in accepted),
            bytes=sum(r["bytes"] for r in accepted),
        ),
    )
    log(
        "scale_scan_done", seconds=time.monotonic() - first, valid=len(accepted), errors=len(errors)
    )
    return accepted


def compare(accepted, report, out, workers):
    release = report / "v3_fingerprints"
    audit = read(release / "audit.json")
    if audit["review_required"] or audit["matches"] or audit["controls"].get("cut", 0) < 32:
        raise ValueError("existing release unresolved")
    roots = list(map(Path, audit["sources"]))
    for p in roots:
        if p.parent != report or sha256(p / "proof.json") != audit["sources"][str(p)]:
            raise ValueError("fingerprint origin")
    index, bank = verify.load(roots)
    orig = len(index)
    if orig != audit["files"] or len(bank) != audit["landmarks"]:
        raise ValueError("incomplete reference")
    total = len(bank) + sum(z["anchors"] for z in accepted)
    storage = np.memmap(local() / "joint.bin", mode="w+", shape=(total,), dtype=DTYPE)
    storage[: len(bank)] = bank
    pos = len(bank)
    del bank
    for r in accepted:
        path = local() / (r["id"] + ".flac")
        fp = np.fromfile(path.with_suffix(".bin"), dtype=DTYPE)
        if len(fp) != r["anchors"]:
            raise ValueError("fingerprint size")
        fp["file"] = len(index)
        storage[pos : pos + len(fp)] = fp
        pos += len(fp)
        index.append(
            dict(
                collection="ssl",
                id=r["id"],
                path=str(path),
                rate=HZ,
                channel=0,
                source=r["family"],
                frames=r["n"] * UNIT,
                source_sha=r["source_sha"],
                file_sha=r["packed_sha"],
                source_pcm=r["normalized"],
            )
        )
    storage.flush()
    assert pos == total
    log("scale_joint", files=len(index), anchors=pos, previous=orig, errors=0)
    controls = verify.controls(index, 32)
    scores = {k: sum(p["results"][k]["found"] for p in controls) for k in controls[0]["results"]}
    save(out / "controls.json", controls)
    if scores != dict(original=32, renamed=32, cut=32, reencoded=32, unrelated=0):
        raise ValueError("fingerprint controls")
    direct = verify.exact(index)
    hits, diagnostics = verify.find_candidates(index, storage, ssl_only=True)
    del storage
    pairs = [p for p in sorted(set(hits) | set(direct)) if p[1] >= orig]

    def inspect(pair):
        left, right = pair
        a, b = index[left], index[right]
        row = dict(
            left=a["id"],
            right=b["id"],
            source=[a["source"], b["source"]],
            exact=sorted(direct.get(pair, ())),
            existing=left < orig,
        )
        if pair in hits:
            values = []
            for h, i, j in hits[pair]:
                try:
                    v = verify.similarity(*verify.snippet(a, i), *verify.snippet(b, j))
                except (FileNotFoundError, RuntimeError):
                    # Fail closed on protected material no longer staged.
                    row.update(hold=True, unavailable=True)
                    return row
                values.append((*v, h, i, j))
                if abs(v[0]) >= 0.90:
                    break
            rho, lag, n, h, i, j = max(values, key=lambda v: abs(v[0]))
            row.update(rho=rho, lag=lag, n=n, h=h, centers=[i, j])
        row["hold"] = bool(row["exact"] or abs(row.get("rho", 0)) >= 0.9)
        return row

    with ThreadPoolExecutor(workers) as pool:
        verdict = []
        tic = time.monotonic()
        for row in pool.map(inspect, pairs):
            verdict.append(row)
            if time.monotonic() - tic > 55:
                log("scale_waveform", done=len(verdict), total=len(pairs))
                tic = time.monotonic()
    held = set()
    for r in verdict:
        if r["hold"]:
            held.add(r["right"])
            if not r["existing"]:
                held.add(r["left"])
    proof = dict(
        input=sha256(release / "audit.json"),
        controls=scores,
        anchors=total,
        controls_sha=sha256(out / "controls.json"),
        candidates=len(pairs),
        ignored=diagnostics,
        quarantined=sorted(held),
        matches=sum(r["hold"] for r in verdict),
        pairs=write_rows(out / "candidates.jsonl", verdict),
    )
    save(out / "joint.json", proof)
    log("scale_joint_checked", candidates=len(pairs), quarantine=len(held))
    return [r for r in accepted if r["id"] not in held]


def disjoint(items):
    # Check the exact usable 5 s intervals on the source clock, including
    # simultaneous or slightly shifted exports of a single physical recording.
    timelines = defaultdict(list)
    count = Counter()
    for r in items:
        events = timelines[r["family"], r["station"], r["day"]]
        kept = []
        for t in r["slots"]:
            at = r["first_frame"] + r["starts"][t]
            i = bisect_left(events, at)
            if (i and events[i - 1] + UNIT > at) or (i < len(events) and at + UNIT > events[i]):
                continue
            events.insert(i, at)
            kept.append(t)
        r["slots"] = kept
        count[r["family"]] += len(kept)
    return count


def schedule(items, k, hours):
    """Resolve validation first. Ordering uses IDs and availability only."""
    records = [v for v in items if v["family"] == k and v["slots"]]
    counts = Counter()
    valid = Counter()
    for r in records:
        group = r["station"], r["day"]
        delta = min(CAP - counts[group], len(r["slots"]))
        counts[group] += delta
        if r["validation_ok"]:
            valid[r["day"]] += delta
    val = round(hours * HOUR * 0.05)
    train = hours * HOUR - val
    blocked = set()
    plan = []
    for role, goal in [("validation", val), ("train", train)]:
        if role == "validation":
            days_used = set()
            available = 0
            for day in sorted(valid, key=order):
                days_used.add(day)
                blocked.update(d.isoformat() for d in days(dt.date.fromisoformat(day)))
                available += valid[day]
                if available >= goal:
                    break
            pool = [r for r in records if r["day"] in days_used and r["validation_ok"]]
        else:
            pool = [r for r in records if r["day"] not in blocked]
        used = Counter()
        need = goal
        for r in pool:
            if not need:
                break
            g = r["station"], r["day"]
            n = min(len(r["slots"]), need, CAP - used[g])
            if n:
                sample = sorted(sorted(r["slots"], key=lambda t: order(r["id"] + str(t)))[:n])
                row = {key: v for key, v in r.items() if key not in ("slots", "starts")}
                plan.append(
                    dict(row, role=role, slots=sample, frames=[r["starts"][i] for i in sample])
                )
                used[g] += n
                need -= n
        if need:
            return None
    return plan


def choose(items):
    counts = disjoint(items)
    log("scale_available", hours={k: n / HOUR for k, n in counts.items()})
    for total in (700, 600, 500, 400, 300, 200, 100):
        requested = min(550, round(total * 550 / 700))
        for onc in sorted(
            range(max(0, total - 210), min(total, 650) + 1), key=lambda t: abs(t - requested)
        ):
            mb = total - onc
            if onc * HOUR > counts["dori_onc"] or mb * HOUR > counts["pacific_sound"]:
                continue
            second = schedule(items, "pacific_sound", mb)
            if second is None:
                continue
            first = schedule(items, "dori_onc", onc)
            if first is not None:
                return first + second
    raise ValueError("inadequate scale pool")


def pack(plan, root, out):
    root.mkdir(exist_ok=False, parents=True)
    size = sum(r["bytes"] for r in plan)
    remaining = reserve(root, size, floor_gib=26)
    groups = Counter()
    roles = Counter()
    packs = {}
    for r in plan:
        n = len(r["slots"])
        groups[r["family"], r["station"], r["day"]] += n
        roles[r["family"] + "/" + r["role"]] += n
    assert max(groups.values()) <= CAP and len({r["id"] for r in plan}) == len(plan)
    valkeys = {
        (r["family"], t.isoformat())
        for r in plan
        if r["role"] == "validation"
        for t in days(dt.date.fromisoformat(r["day"]))
    }
    assert not any((r["family"], r["day"]) in valkeys for r in plan if r["role"] == "train")
    tic = time.monotonic()
    for j in range(0, len(plan), 192):
        name = f"shard-{j // 192:03}.bin"
        dst = root / name
        with dst.open("xb") as w:
            for r in plan[j : j + 192]:
                path = local() / (r["id"] + ".flac")
                r.update(pack=name, offset=w.tell())
                with path.open("rb") as f:
                    while b := f.read(2**20):
                        w.write(b)
                if w.tell() - r["offset"] != r["bytes"]:
                    raise ValueError("pack length")
        packs[name] = sha256(dst)
        if time.monotonic() - tic >= 55:
            tic = time.monotonic()
            log(
                "scale_export",
                files=min(len(plan), j + 192),
                total=len(plan),
                free=reserve(root, floor_gib=24),
            )
    receipt = dict(
        windows={k: 2 * n for k, n in roles.items()},
        groups=len(groups),
        maximum=max(groups.values()) * 5,
        files=len(plan),
        parents=write_rows(root / "selected.jsonl", plan),
        bytes=size,
        free_before=remaining,
        packs=packs,
        audit=sha256(out / "joint.json"),
        source=sha256(Path(__file__)),
    )
    save(root / "checked.json", receipt)
    save(out / "release.json", receipt)
    log(
        "exported",
        hours=sum(roles.values()) / HOUR,
        files=len(plan),
        bytes=size,
        groups=len(groups),
        errors=0,
    )


def main():
    out = Path(os.environ["MMB_OUT"])
    base = Path(os.environ["MMB_Y"])
    root = base / "datasets/marine-mammal-bench" / os.environ["MMB_JOB"]
    workers = int(os.environ["MMB_CPU"])
    local().mkdir()
    log(
        "scale_start",
        workers=workers,
        scratch=reserve(local(), 55 * GIB),
        shared=reserve(base, 26 * GIB),
    )
    items, meta = inventory()
    save(out / "proposal.json", meta)
    accepted = gather(items, out, workers)
    usable = compare(accepted, base / "reports/marine-mammal-bench", out, workers)
    plan = choose(usable)
    save(
        out / "selection.json",
        dict(
            hours=sum(len(r["slots"]) for r in plan) / HOUR,
            plan=write_rows(out / "plan.jsonl", plan),
            bytes=sum(r["bytes"] for r in plan),
        ),
    )
    pack(plan, root, out)


if __name__ == "__main__":
    main()
