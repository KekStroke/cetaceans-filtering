"""Collect parent blocks on MLS with resumable receipts and bounded local scratch."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

import soundfile as sf

from .choose import blocks, choose, location, validation_days
from .collection import node, plan, stem
from .io import key, log, read, reserve, save, sha256, write_rows
from .master import Exclusion, RATE, WINDOW, catalog, retrieve


def retain(s, pid, choice, root, dori):
    suffix = s.get("_revision_dir", "")
    base = root / "audio" / (stem(s)+suffix) / pid[:2]
    base.mkdir(exist_ok=True, parents=True)
    start = min(choice["starts"])
    stop = max(choice["starts"]) + WINDOW
    if suffix and pid in s["_carry"]:
        rec = s["_carry"][pid]
        length = rec["parent_n_samples_32k"]
        old = Path(rec["master_path"])
        if (rec["revision"] != choice["row"]["revision"] or not old.resolve().is_relative_to(root.resolve())
                or old.is_symlink() or old.stat().st_size != rec["master_bytes"]):
            raise ValueError("old identity changed")
        if rec["block_start_sample_32k"] <= max(0, start-512) and rec["block_stop_sample_32k"] >= min(length, stop+512):
            return rec
    receipt = base / (pid+".json")
    path = base / (pid+".flac")
    if receipt.exists():
        rec = read(receipt)
        length = rec["parent_n_samples_32k"]
        if (rec["parent_id"] != pid or rec["revision"] != choice["row"]["revision"] or
                path.stat().st_size != rec["master_bytes"]):
            raise ValueError("stale partial acquisition")
        if rec["block_start_sample_32k"] <= max(0, start-512) and rec["block_stop_sample_32k"] >= min(length, stop+512):
            return rec
    reserve(root, 2**30)
    with tempfile.TemporaryDirectory() as scratch:
        full = retrieve(s, choice["row"], Path(scratch), dori)
        length = full["parent_n_samples_32k"]
        # Include the entire last partial window's support. Small parents are kept whole.
        left, right = max(0, start-512), min(length, stop+512)
        if length <= RATE*660 or left >= right:
            left, right = 0, length
        part = path.with_suffix(".part")
        import hashlib
        pcm = hashlib.sha256()
        with sf.SoundFile(full["master_path"]) as src, sf.SoundFile(
                part, "w", samplerate=RATE, channels=1, subtype="PCM_24", format="FLAC") as dst:
            src.seek(left)
            while src.tell() < right:
                v = src.read(min(2**19, right-src.tell()), dtype="int32")
                if not len(v):
                    raise IOError("master read ended early")
                dst.write(v)
                pcm.update(v)
        verify = hashlib.sha256()
        with sf.SoundFile(part) as check:
            if len(check) != right-left or check.channels != 1 or check.subtype != "PCM_24":
                raise IOError("bad crop")
            for v in check.blocks(blocksize=2**18, dtype="int32"):
                verify.update(v)
        if verify.digest() != pcm.digest():
            raise IOError("FLAC changed after crop")
        full.update(full_master_pcm=full["master_pcm_sha256"], full_master_sha=full["master_sha256"],
                    master_pcm_sha256=pcm.hexdigest(), master_sha256=sha256(part), master_bytes=part.stat().st_size,
                    master_path=str(path), block_start_sample_32k=left, block_stop_sample_32k=right)
        if suffix:
            full["revision_dir"] = suffix
        os.replace(part, path)
        save(receipt, full)
        return full


def attempt(s, pid, item, root, dori):
    """Convert errors before the future can retain an entire decoder traceback."""
    try:
        return retain(s, pid, item, root, dori), None, None
    except Exclusion as e:
        return None, str(e) or "excluded by converter", None
    except Exception as e:
        return None, None, type(e).__name__ + " " + str(e).split("?")[0][:120]


def shorten(pools, actual, invalid):
    for k in pools:
        pools[k] = [(rank, p, start, min(stop, actual.get(p, stop)), row)
                    for rank, p, start, stop, row in pools[k]
                    if p not in invalid and actual.get(p, stop) > start]
    return pools


def extend_validation(s, root, pools, protected, exhausted):
    """A new group may enter only after verification of a real shortfall."""
    station = node(s)
    dates = read(root/"inventory"/(stem(s)+".jsonl.receipt"))["days"]
    current = protected[station].intersection(dates)
    capacity = Counter()
    for (day, _), blocks_at_hour in pools.items():
        capacity[day] += sum(b-a for _, _, a, b, _ in blocks_at_hour)
    if (sum(capacity[d] > 0 for d in current) >= 2 and
            sum(min(7200, capacity[d]) for d in current) >= s["validation"]):
        return False
    depleted = {d for d in current if not capacity[d]}
    exhausted.update(depleted)
    protected[station].difference_update(depleted)
    order = sorted(set(dates) - current - exhausted, key=lambda d: (key("MMB21", "val", station+"/"+d), d))
    if not order:
        raise ValueError("no more validation dates for " + stem(s))
    day = order[0]
    protected[station].add(day)
    log("date_replacement", exhausted=sorted(exhausted), added=day, availability=dict(capacity))
    return True


def add_verified_rejections(s, root, sources, invalid, actual):
    for folder in sources:
        proof = read(folder/"proof.json")
        if proof["stratum"] != stem(s):
            continue
        if (proof["inventory"] != sha256(root/"inventory"/(stem(s)+".jsonl.gz"))
                or proof["table"] != sha256(folder/"screen.jsonl")):
            raise ValueError("invalid queue certificate")
        count = 0
        from .io import rows
        for r in rows(folder/"screen.jsonl"):
            if not r["failure"]:
                continue
            if r["error"] or not r["failure"].startswith("prefix overload: sample=") or r["id"] in actual:
                raise ValueError("conflicting checks on prefix")
            invalid.setdefault(r["id"], r["failure"])
            count += 1
        if count != proof["rejected"]:
            raise ValueError("incomplete queue certificate")
        log("prefetched", certificate=proof["table"], rejected=count)


def harvest(s, root, out, reserved, dori, workers, readers=0, screens=(), live=()):
    import resource  # Linux MLS worker memory, in KiB
    label = stem(s)
    dest = s.get("_stage", root / "provisional" / label)
    dest.mkdir(exist_ok=True, parents=True)
    log("stratum", stratum=label, free=reserve(root), workers=workers)
    invalid = read(dest/"excluded.json") if (dest/"excluded.json").exists() else {}
    actual = read(dest/"lengths.json") if (dest/"lengths.json").exists() else {}
    add_verified_rejections(s, root, screens, invalid, actual)
    pending = set(live)
    completed = {}
    # Only full selected parents create calendar links. Do not chain an
    # entire continuous deployment through unused midnight recordings.
    protected = {station: set(days) for station, days in reserved.items()}
    for role in ("validation", "train"):
        if role == "train":
            for rec in completed.values():
                a = dt.datetime.fromisoformat(rec["utc"])
                end = a + dt.timedelta(microseconds=(rec["source_frames"]*1_000_000-1)//rec["source_header_hz"])
                protected.setdefault(rec["node"], set()).update((a.date().isoformat(), end.date().isoformat()))
        pools = None
        cache = {}
        exhausted = set()
        checked = set(actual)
        iteration = 0
        while True:
            iteration += 1
            if role == "train":
                ready = sorted(d for d in pending if (d/"proof.json").is_file())
                if ready:
                    add_verified_rejections(s, root, ready, invalid, actual)
                    pending.difference_update(ready)
                    if pools is not None:
                        pools = shorten(pools, actual, invalid)
            if pools is None:
                pools = blocks(s, root, protected, role, actual, invalid)
            if (s["family"] == "Orcasound" and role == "validation" and
                    extend_validation(s, root, pools, protected, exhausted)):
                pools = None
                continue
            picked = choose(s, pools, role)
            # For short live recordings a single defect can expose another.
            # Keep receipts for whole parents during this role only.
            records = {p: cache[p] for p in picked if p in cache}
            log("fetch", stratum=label, role=role, parents=len(picked), quota=s[role], defects=len(invalid))
            last = time.monotonic()
            failed = {}
            rejected = set()
            with ThreadPoolExecutor(workers) as pool:
                todo = {pool.submit(attempt, s, p, item, root, dori): p for p, item in picked.items() if p not in records}
                for future in as_completed(todo):
                    pid = todo.pop(future)
                    rec, defect, error = future.result()
                    if defect:
                        invalid[pid] = defect
                        rejected.add(pid)
                    elif error:
                        failed[pid] = error
                    else:
                        records[pid] = rec
                    if time.monotonic()-last > 55:
                        save(dest/"excluded.json", invalid)
                        log("progress", stratum=label, role=role, finished=len(records), total=len(picked),
                            failed=len(failed), excluded=len(invalid), free=reserve(root),
                            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                        last = time.monotonic()
            save(dest/"excluded.json", invalid)
            if failed:
                save(out/(label+"-transfer-errors.json"), failed)
                raise IOError(f"transfer errors {len(failed)}: {next(iter(failed.values()))}")
            if readers and s["family"] == "Orcasound" and rejected:
                from .prefix_check import lookahead
                checked.update(records)
                depth = 3
                if s["recorder_id"] == "rpi_port_townsend":
                    depth = 25 if iteration < 3 else 6
                invalid.update(lookahead(s, pools, rejected, checked, readers, depth=depth,
                                        progress=lambda found: save(dest/"excluded.json", {**invalid, **found})))
                save(dest/"excluded.json", invalid)
            previous = actual.copy()
            actual.update({p: rec["parent_n_samples_32k"]//WINDOW for p, rec in records.items()})
            save(dest/"lengths.json", actual)
            if s["family"] == "Orcasound":
                cache.update({p: r for p, r in records.items()
                              if (r["block_start_sample_32k"] == 0 and
                                  r["block_stop_sample_32k"] == r["parent_n_samples_32k"])})
                if all(actual[p] <= previous.get(p, 12) for p in records):
                    # A shorter prefix can only shorten or delete existing
                    # hourly blocks. Its start and sort key never change.
                    pools = shorten(pools, actual, invalid)
                else:
                    pools = None
            else:
                pools = None
            if len(records) == len(picked) and all(
                    max(r["starts"]) + WINDOW <= actual[p]*WINDOW for p, r in picked.items()):
                if s["family"] in ("Orcasound", "MBARI Pacific Sound") and actual != previous:
                    continue
                break
        if set(picked) & completed.keys():
            raise ValueError("parent assigned across roles")
        for pid, item in picked.items():
            rec = records[pid]
            rec = dict(rec, starts=sorted(item["starts"]), split=role, group_id=item["group_id"],
                       node=location(s, item["row"]))
            completed[pid] = rec
        write_rows(dest/(role+".jsonl"), (completed[p] for p in sorted(picked)))
        if role == "validation":
            save(dest/"reservations.json", dict(active={k: sorted(v) for k, v in protected.items()},
                                                 exhausted=sorted(exhausted)))
    observed = Counter()
    for rec in completed.values():
        observed[rec["split"]] += len(rec["starts"])
    if any(observed[k] != s[k] for k in ("validation", "train")):
        raise ValueError("incomplete quota")
    summary = dict(stratum=label, roles=observed, parents=len(completed), excluded=len(invalid),
                   input_bytes=sum(v["source_bytes"] for v in completed.values()),
                   master_bytes=sum(v["master_bytes"] for v in completed.values()),
                   digests={role:sha256(dest/(role+".jsonl")) for role in observed})
    save(dest/"verified-counts.json", summary)
    log("retained", **summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("family")
    ap.add_argument("--sites", type=Path, help="Deployment receipt for DORI-ONC")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--screens", type=Path, nargs="*", default=[])
    ap.add_argument("--live", type=Path, nargs="*", default=[], help="Use certificates only once finalized")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--prefix-readers", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    if not 0 <= args.part < args.parts:
        raise ValueError("invalid partition")
    all_strata = plan(args.plan)
    target = [s for s in all_strata if s["family"].startswith(args.family)]
    if not target:
        raise ValueError("empty family")
    if args.family.startswith("DORI"):
        receipt = read(args.sites)
        if sha256(args.root/"inventory/DORI.csv") != receipt["catalog"]:
            raise ValueError("DORI metadata changed")
        for s in target:
            s["sites"] = receipt["sites"][s["stratum"]]
    # Each physical station in this plan belongs to just one source family.
    # Compute reservations jointly across all its strata, including other partitions.
    reserved = validation_days(target, args.root)
    save(args.out / "validation_days.json", reserved)
    dori = catalog(args.root / "inventory/DORI.csv") if args.family.startswith("DORI") else {}
    failures, done = {}, []
    for s in target[args.part::args.parts]:
        try:
            done.append(harvest(s, args.root, args.out, reserved, dori, args.workers, args.prefix_readers, args.screens, args.live))
        except Exception as e:
            failures[stem(s)] = type(e).__name__ + ": " + str(e).split("?")[0][:200]
            log("failed", stratum=stem(s), error=failures[stem(s)])
            if isinstance(e, OSError) and e.errno == 28:
                raise
        save(args.out/"collection.json", dict(complete=done, errors=failures))
    log("complete", family=args.family, retained=len(done), failed=len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
