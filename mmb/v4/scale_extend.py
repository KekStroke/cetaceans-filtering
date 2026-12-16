"""Calendar refinement using the accepted physical pool and reusable packs.

The initial audit supplies a permanent exclusion list. We process only unused
archive parents plus the existing compressed data. All usable audio is screened
again, because dropping parents changes collision-bucket sizes.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf

from mmb.io import log, read, reserve, rows, save, sha256, write_rows

from .scale_calendar import schedule
from .scale_check import GIB, acoustic_index, compare, disjoint, emit, local
from .scale_source import CAP, HZ, UNIT, inventory, order


def old_member(root, r):
    pack = root / r["pack"]
    if pack.parent != root or pack.is_symlink():
        raise ValueError("invalid source pack")
    with pack.open("rb") as h:
        h.seek(r["offset"])
        data = h.read(r["bytes"])
    if len(data) != r["bytes"] or hashlib.sha256(data).hexdigest() != r["packed_sha"]:
        raise ValueError("changed member")
    return data


def prepare(job):
    number, root, row = job
    if root is None:
        return emit(number, row)
    path = local() / (row["id"] + ".flac")
    data = old_member(root, row)
    with path.open("xb") as f:
        f.write(data)
    anchors = acoustic_index(path, number, row["pcm"])
    if anchors != row["anchors"]:
        raise ValueError("landmark count changed")
    digests = []
    with sf.SoundFile(path) as f:
        if (
            f.samplerate != HZ
            or len(f) != row["n"] * UNIT
            or f.channels != 1
            or f.subtype != "PCM_16"
        ):
            raise ValueError("previous member")
        slots = row["slots"]
        for i in range(0, len(slots), 24):
            use = slots[i : i + 24]
            if use[-1] == use[0] + len(use) - 1:
                f.seek(use[0] * UNIT)
                block = f.read(UNIT * len(use), dtype="int16")
            else:
                block = np.empty(len(use) * UNIT, np.int16)
                for j, slot in enumerate(use):
                    f.seek(slot * UNIT)
                    block[j * UNIT : (j + 1) * UNIT] = f.read(UNIT, dtype="int16")
            parts = block.reshape(len(use), 2, UNIT // 2)
            if not np.all(np.ptp(parts.astype(np.int32), axis=-1)):
                raise ValueError("silent segment in base release")
            digests.extend(tuple(hashlib.sha256(h).digest() for h in pair) for pair in parts)
    row["starts"] = dict(zip(slots, row["frames"]))
    return row, slots, digests


def gather(previous, source, workers, out):
    proof = read(source / "checked.json")
    ledger = read(previous / "joint.json")
    scan = read(previous / "scan.json")
    items, proposal = inventory()
    if (
        sha256(source / "selected.jsonl") != proof["parents"]
        or sha256(previous / "joint.json") != proof["audit"]
        or read(previous / "release.json") != proof
        or read(previous / "proposal.json") != proposal
        or scan["checked"] != len(items)
        or scan["excluded"]
    ):
        raise ValueError("unverified initial screening")
    reject = set(ledger["quarantined"])
    used = list(rows(source / "selected.jsonl"))
    ids = {r["id"] for r in used}
    if len(ids) != proof["files"] or ids & reject:
        raise ValueError("previous exclusion or duplicate")
    fresh = [r for r in items if r["id"] not in reject | ids]
    if len(fresh) + len(reject) + len(used) != len(items):
        raise ValueError("initial coverage")
    tasks = [(i, source if i < len(used) else None, r) for i, r in enumerate(used + fresh)]
    log("refine_plan", reused=len(used), fresh=len(fresh), permanently_excluded=len(reject))
    seen, accepted = set(), []
    tick = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, (r, slots, pairs) in enumerate(pool.map(prepare, tasks, chunksize=1)):
            if len(slots) != len(pairs):
                raise ValueError("missing half-window")
            keep = []
            for slot, (a, b) in zip(slots, pairs):
                if a == b or a in seen or b in seen:
                    if i < len(used):
                        raise ValueError("existing set has a repeated half")
                    continue
                seen.update((a, b))
                keep.append(slot)
            if keep:
                accepted.append(dict(r, slots=keep))
            if time.monotonic() - tick > 55:
                log("refine_progress", done=i + 1, total=len(tasks), halves=len(seen), errors=0)
                tick = time.monotonic()
    save(
        out / "candidates_checked.json",
        dict(
            reused=len(used),
            fresh=len(fresh),
            accepted=len(accepted),
            halves=len(seen),
            excluded=len(reject),
            prior=proof["audit"],
            prior_index=proof["parents"],
        ),
    )
    return accepted, ids, reject


def choose(items, assignment):
    """Select disjoint training and validation days with exact family quotas."""
    plan = []
    for family, allocation in assignment["schedule"].items():
        pool = sorted((r for r in items if r["family"] == family), key=lambda x: x["id"])
        used = Counter()
        for role in ("validation", "train"):
            need = allocation[role]
            for r in pool:
                d = r["day"]
                if role == "validation":
                    if d not in allocation["held"] or not r["validation_ok"]:
                        continue
                elif d in allocation["excluded"]:
                    continue
                key = r["station"], d
                take = min(need, CAP - used[key], len(r["slots"]))
                if not take:
                    continue
                selected = sorted(sorted(r["slots"], key=lambda j: order(r["id"] + str(j)))[:take])
                rec = {
                    k: v
                    for k, v in r.items()
                    if k not in ("slots", "frames", "starts", "pack", "offset")
                }
                plan.append(
                    dict(rec, role=role, slots=selected, frames=[r["starts"][j] for j in selected])
                )
                used[key] += take
                need -= take
                if need == 0:
                    break
            if need:
                raise ValueError("insufficient calendar capacity")
    return plan


def pack(plan, old_ids, root, out, parent_sha):
    """Store only new compressed bytes. Seal the logical shards of reused audio."""
    root.mkdir(exist_ok=False, parents=True)
    additional = sum(r["bytes"] for r in plan if r["id"] not in old_ids)
    free = reserve(root, additional, floor_gib=26)
    groups, roles = Counter(), Counter()
    for r in plan:
        groups[r["family"], r["station"], r["day"]] += len(r["slots"])
        roles[r["family"] + "/" + r["role"]] += 2 * len(r["slots"])
    if max(groups.values()) > CAP or len(plan) != len({r["id"] for r in plan}):
        raise ValueError("repeated record or exceeded calendar limit")
    hashes = {}
    index = []
    tick = time.monotonic()
    for prior in (True, False):
        records = [r for r in plan if (r["id"] in old_ids) == prior]
        prefix = "reuse" if prior else "addition"
        for j in range(0, len(records), 128):
            key = f"{prefix}-{j // 128:03d}.bin"
            offset = 0
            digest = hashlib.sha256()
            with nullcontext() if prior else (root / key).open("xb") as stream:
                for r in records[j : j + 128]:
                    buf = (local() / (r["id"] + ".flac")).read_bytes()
                    if len(buf) != r["bytes"] or hashlib.sha256(buf).hexdigest() != r["packed_sha"]:
                        raise ValueError("staged member changed")
                    digest.update(buf)
                    index.append(dict(r, offset=offset, pack=key))
                    offset += len(buf)
                    if not prior:
                        stream.write(buf)
            hashes[key] = digest.hexdigest()
            if time.monotonic() - tick > 55:
                log(
                    "logical_pack",
                    done=len(index),
                    total=len(plan),
                    free=reserve(root, floor_gib=24),
                )
                tick = time.monotonic()
    proof = dict(
        windows=dict(roles),
        groups=len(groups),
        maximum=max(groups.values()) * 5,
        files=len(plan),
        parents=write_rows(root / "selected.jsonl", index),
        bytes=sum(r["bytes"] for r in plan),
        additional_bytes=additional,
        free_before=free,
        packs=hashes,
        parent_release=parent_sha,
        audit=sha256(out / "joint.json"),
        assignment=sha256(out / "calendar.json"),
        source=sha256(Path(__file__)),
    )
    save(root / "checked.json", proof)
    save(out / "release.json", proof)
    log(
        "refine_complete",
        hours=sum(roles.values()) / 1440,
        additional_bytes=additional,
        files=len(index),
        sha256=sha256(root / "checked.json"),
        errors=0,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("previous", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("parent_sha")
    a = p.parse_args()
    if (
        not a.previous.is_absolute()
        or not a.source.is_absolute()
        or sha256(a.source / "checked.json") != a.parent_sha
    ):
        raise ValueError("source release")
    base, out = Path(os.environ["MMB_Y"]), Path(os.environ["MMB_OUT"])
    root = base / "datasets/marine-mammal-bench" / os.environ["MMB_JOB"]
    workers = int(os.environ["MMB_CPU"])
    local().mkdir()
    log(
        "refine_start",
        workers=workers,
        scratch=reserve(local(), 50 * GIB),
        shared=reserve(base, 9 * GIB),
    )
    inspected, old_ids, held = gather(a.previous, a.source, workers, out)
    usable = compare(inspected, base / "reports/marine-mammal-bench", out, workers)
    if any(r["id"] in held for r in usable):
        raise ValueError("previous quarantine violated")
    disjoint(usable)
    plan = schedule(usable)
    save(out / "calendar.json", plan)
    if plan["hours"] == 600:
        save(
            out / "fallback.json",
            dict(unchanged=a.parent_sha, reason="insufficient eligible hours"),
        )
        log("refine_fallback", hours=600, errors=0)
        return
    selection = choose(usable, plan)
    if sum(len(r["slots"]) for r in selection) != 720 * plan["hours"]:
        raise ValueError("duration")
    pack(selection, old_ids, root, out, a.parent_sha)


if __name__ == "__main__":
    main()
