"""Exclude entire disputed components, then replay only their stratum queues."""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from .choose import validation_days
from .collection import plan, stem
from .harvest import harvest
from .io import log, read, rows, save, sha256


def replay(plan_path, root, folder, out, label, workers):
    proof = read(folder/"audit.json")
    audit = sha256(folder/"audit.json")
    if not proof["review_required"] or proof["pairs"] != sha256(folder/"candidates.jsonl"):
        raise ValueError("no auditable dispute")
    disputed = {r[k] for r in rows(folder/"candidates.jsonl") if r["hold"]
                for k, typ in zip(("left", "right"), r["collection"]) if typ == "ssl"}
    if disputed != set(proof["review_required"]):
        raise ValueError("incomplete hold set")
    specs = plan(plan_path)
    s, = (s for s in specs if stem(s) == label)
    if s["family"] not in ("NOAA SanctSound", "Orcasound", "MBARI Pacific Sound") and not s["family"].startswith("BOEM"):
        raise ValueError("a deployment-specific replay is required")
    family = [r for r in specs if r["family"] == s["family"]]
    reserved = validation_days(family, root)
    dest = root/"provisional"/label
    old = read(dest/"verified-counts.json")
    carry = {}
    for role, h in old["digests"].items():
        file = dest/(role+".jsonl")
        if sha256(file) != h:
            raise ValueError("unverified manifest")
        carry.update({r["parent_id"]:r for r in rows(file)})
    excluded = disputed.intersection(carry)
    if not excluded:
        raise ValueError("no disputed parents selected in this stratum")
    suffix = "_refill_"+audit[:12]
    store = root/"replays"/(label+suffix)
    archive = store/"original"
    archive.mkdir(parents=True, exist_ok=True)
    for file in dest.iterdir():
        if file.is_symlink() or not file.is_file():
            raise ValueError("unexpected provisional entry")
        dst = archive/file.name
        if not dst.exists():
            shutil.copyfile(file, dst)
        if sha256(dst) != sha256(file):
            raise ValueError("provisional state changed")
    stage = store/"candidate"
    stage.mkdir(exist_ok=True)
    for name in ("lengths.json", "excluded.json"):
        if (archive/name).exists() and not (stage/name).exists():
            shutil.copyfile(archive/name, stage/name)
    previous = read(stage/"excluded.json") if (stage/"excluded.json").exists() else {}
    previous.update({p:"fingerprint dispute "+audit for p in excluded})
    save(stage/"excluded.json", previous)
    s.update(_revision_dir=suffix, _carry=carry, _stage=stage)
    log("quarantine", stratum=label, parents=len(excluded), audit=audit)
    summary = harvest(s, root, out, reserved, {}, workers, 4 if s["family"] == "Orcasound" else 0)
    fresh = {}
    for role, digest in summary["digests"].items():
        if sha256(stage/(role+".jsonl")) != digest:
            raise ValueError("unstable refill")
        for r in rows(stage/(role+".jsonl")):
            pid = r["parent_id"]
            if pid in disputed or pid in fresh or (pid in carry and r["split"] != carry[pid]["split"]):
                raise ValueError("held parent reused or split changed")
            fresh[pid] = r
    if summary["roles"] != old["roles"] or set(fresh).intersection(excluded):
        raise ValueError("invalid replay")
    new = [pid for pid, r in fresh.items() if r.get("revision_dir") == suffix]
    record = dict(audit=audit, before=old, after=summary, excluded=sorted(excluded),
                  omitted=sorted(set(carry)-set(fresh)), created=sorted(new),
                  transfer=label+suffix if new else None)
    save(store/"replay.json", record)
    if read(dest/"verified-counts.json") != old:
        raise RuntimeError("concurrent change")
    # Commit by whole-directory rename under one writer. Restore on publication failure.
    os.rename(dest, store/"previous")
    try:
        os.rename(stage, dest)
    except BaseException:
        os.rename(store/"previous", dest)
        raise
    save(out/"replay.json", record)
    log("replaced", affected=len(excluded), added=len(new), transfer=record["transfer"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("plan", "root", "folder", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("label")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    replay(args.plan, args.root, args.folder, args.out, args.label, args.workers)
