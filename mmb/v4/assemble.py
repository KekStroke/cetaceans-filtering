"""Check a logical release and stream its members or rebuild them on local scratch."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

from mmb.io import log, read, reserve, rows, sha256


def verified(root, digest):
    if not root.is_absolute() or sha256(root / "checked.json") != digest:
        raise ValueError("wrong physical inventory")
    proof = read(root / "checked.json")
    if sha256(root / "selected.jsonl") != proof["parents"]:
        raise ValueError("changed selections")
    entries = list(rows(root / "selected.jsonl"))
    if len(entries) != proof["files"] or len({r["id"] for r in entries}) != len(entries):
        raise ValueError("duplicate or missing parent")
    return proof, entries


def assemble(prior, update, digest, dest=None):
    present, current = verified(update, digest)
    base, old = verified(prior, present["parent_release"])
    parents = {r["id"]: r for r in old}
    free = 0
    locations = {}
    if dest is not None:
        if not dest.is_absolute():
            raise ValueError("absolute destination required")
        dest.mkdir(parents=True, exist_ok=False)
        free = reserve(dest, present["bytes"])
    grouped = {}
    for r in current:
        grouped.setdefault(r["pack"], []).append(r)
    if set(grouped) != set(present["packs"]):
        raise ValueError("manifest mismatch")
    log("assemble_start", parents=len(current), scratch=free, shards=len(grouped))
    tic = time.monotonic()
    reuse = fresh = 0
    for i, (key, records) in enumerate(grouped.items()):
        if key != Path(key).name or not key.endswith(".bin"):
            raise ValueError("pack name")
        check = hashlib.sha256()
        cursor = 0
        with (dest / key).open("xb") if dest is not None else nullcontext() as target:
            for claim in records:
                if cursor != claim["offset"]:
                    raise ValueError("target offset mismatch")
                prev = parents.get(claim["id"])
                if prev is not None:
                    if (
                        not key.startswith("reuse-")
                        or prev["pack"] not in base["packs"]
                        or Path(prev["pack"]).name != prev["pack"]
                    ):
                        raise ValueError("base shard reference")
                    prev_frames = dict(zip(prev["slots"], prev["frames"]))
                    if (
                        any(
                            prev[k] != claim[k]
                            for k in ("packed_sha", "bytes", "family", "day", "station")
                        )
                        or [prev_frames[s] for s in claim["slots"]] != claim["frames"]
                    ):
                        raise ValueError("unexpected old interval")
                    path, offset = prior / prev["pack"], prev["offset"]
                    reuse += claim["bytes"]
                else:
                    if not key.startswith("addition-"):
                        raise ValueError("missing base membership")
                    path, offset = update / key, claim["offset"]
                    fresh += claim["bytes"]
                if path.is_symlink():
                    raise ValueError("unexpected symlink")
                with path.open("rb") as source:
                    source.seek(offset)
                    data = source.read(claim["bytes"])
                if (
                    len(data) != claim["bytes"]
                    or hashlib.sha256(data).hexdigest() != claim["packed_sha"]
                ):
                    raise ValueError("changed FLAC payload")
                if target is not None:
                    target.write(data)
                locations[claim["id"]] = path, offset
                cursor += len(data)
                check.update(data)
        if check.hexdigest() != present["packs"][key]:
            raise ValueError("logical pack hash mismatch")
        if time.monotonic() - tic >= 55:
            log("assembly", shards=i + 1, total=len(grouped), bytes=reuse + fresh, errors=0)
            tic = time.monotonic()
    if fresh != present["additional_bytes"] or fresh + reuse != present["bytes"]:
        raise ValueError("incorrect byte budget")
    if dest is not None:
        for name in ("selected.jsonl", "checked.json"):
            shutil.copyfile(update / name, dest / name)
    log("assemble_done", previous_bytes=reuse, new_bytes=fresh, errors=0, streamed=dest is None)
    return locations


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("previous", "update", "scratch"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    assemble(args.previous, args.update, args.sha256, args.scratch)
