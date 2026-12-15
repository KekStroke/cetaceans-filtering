"""Supplementary clip-split Perch results. Retain the development-overlap flag."""

import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from mmb.io import read, save, sha256
from mmb.species import PERCH, evaluate


def run():
    root = Path(os.environ["MMB_Y"]) / "reports/marine-mammal-bench"
    destination = Path(os.environ["MMB_OUT"])
    path = root / "v3_perch_gpu/species"
    linked = root / "v3_perch_eval" / PERCH / "linked"
    check = read(linked / "scores.json")
    if (
        not check["reference"]
        or check["hashes"]["features"] != sha256(path / PERCH / "features.npy")
        or check["hashes"]["predictions"] != sha256(linked / "predictions.jsonl")
    ):
        raise ValueError("unverified tape comparator")
    with threadpool_limits(limits=1):
        result = evaluate(
            PERCH,
            path,
            root / "v3_roles",
            "pcm_f32",
            destination,
            int(os.environ["MMB_CPU"]),
            reference_clip=True,
        )
    if (
        not result["reference"]
        or result["classes"] != check["classes"]
        or result["clips"] != check["clips"]
    ):
        raise ValueError("taxonomy or reference flag")
    save(destination / "summary.json", [check, result])


if __name__ == "__main__":
    run()
