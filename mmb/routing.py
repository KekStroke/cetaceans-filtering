"""Route blind records without carrying a target annotation into the encoder."""
import argparse
from collections import Counter
from pathlib import Path

from .io import log, read, rows, save, sha256, write_rows


def run(root, out):
    base = read(root / "audio.json")
    data = {}
    for file in ("inputs", "source", "internal_key"):
        name = file + ".jsonl"
        if sha256(root/name) != base["hashes"][name]:
            raise IOError("pack hash mismatch")
        data[file] = {r["id"]: r for r in rows(root/name)}
    if len(data["inputs"]) != base["count"] or data["inputs"].keys() != data["internal_key"].keys():
        raise ValueError("pack coverage")
    allowed = {"id", "task", "role", "roles", "archive", "strict", "duration_ns"}
    summary = Counter()
    seconds = Counter()
    routing = []
    for ident, r in data["inputs"].items():
        task = r["task"]
        truth = data["internal_key"][ident]
        summary[task] += 1
        if task == "clips":
            summary["clip_windows"] += 1 + max(0, r["samples"] - 16000 + 1599) // 1600
        if task == "clicks":
            source = (truth["archive"] == "D" and truth["role"] in ("train", "dev", "calibration")
                      or truth["archive"] == "W" and truth["strict"])
            if source != (ident in data["source"]):
                raise ValueError("source role mismatch")
            seconds[truth.get("role", truth["archive"])] += truth["duration_ns"] / 1e9
            summary["blocks"] += 1 + max(0, r["samples"]-40000+19999)//20000
        elif (ident in data["source"]) != (task == "clips"):
            raise ValueError("target record in training manifest")
        if task in ("field", "clicks"):
            routing.append({k: v for k, v in truth.items() if k in allowed})
    receipt = dict(counts=summary, seconds=seconds, base=sha256(root / "audio.json"),
                   route=write_rows(out / "route.jsonl", routing))
    save(out / "route.json", receipt)
    log("coverage", **receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
