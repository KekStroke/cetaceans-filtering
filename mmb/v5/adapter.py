"""Fit nested probes on one new, immutable feature export.

Rows are joined by ID. An export's weights and audio digests are declarations,
not evidence that the upstream encoder has never seen the evaluation archive.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from .evaluation import Design, PREDICTIONS, ROUTES, checksum, require
from .selector import put, select, serial, sig


def export(
    path: Path,
    ids: Sequence[str],
    depths: Sequence[int],
    features: np.ndarray,
    *,
    weights_sha256: str,
    inputs_sha256: str,
):
    """features[n, layer, channel] must be computed without downstream labels."""
    tensors = dict(
        ids=np.asarray(ids),
        depths=np.asarray(depths),
        features=np.asarray(features),
        weights_sha256=np.asarray(weights_sha256),
        inputs_sha256=np.asarray(inputs_sha256),
    )
    validate(tensors)
    with path.open("xb") as f:
        np.savez(f, **tensors)


def validate(tensors):
    required = {"ids", "depths", "features", "weights_sha256", "inputs_sha256"}
    require(set(tensors) == required, "invalid export fields")
    ids, depths, x = (tensors[k] for k in ("ids", "depths", "features"))
    require(
        ids.ndim == 1
        and ids.dtype.kind == "U"
        and len(set(ids)) == len(ids) > 0
        and all(i and i.strip() == i for i in ids),
        "invalid feature IDs",
    )
    require(
        depths.ndim == 1 and depths.dtype.kind in "iu" and len(set(depths)) == len(depths) > 0,
        "invalid depths",
    )
    require(
        x.ndim == 3
        and x.shape[:2] == (len(ids), len(depths))
        and x.shape[2] > 0
        and x.dtype.kind == "f"
        and np.isfinite(x).all(),
        "invalid features",
    )
    for name in ("weights_sha256", "inputs_sha256"):
        require(
            tensors[name].shape == () and re.fullmatch("[0-9a-f]{64}", str(tensors[name])),
            f"invalid {name}",
        )


def evaluate(
    folds: Path,
    archive: Path,
    output: Path,
    model: str,
    *,
    fixed_layer: int | None = None,
    fixed_c: float = 0.1,
):
    """Commit inputs, then select, fit and predict once per external fold."""
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", model), "invalid model ID")
    require(np.isfinite(fixed_c) and fixed_c > 0, "invalid regularization")
    mode = "nested" if fixed_layer is None else "fixed"
    hashes = [checksum(folds), checksum(archive)]
    design = Design.read(folds)
    with np.load(archive, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate export fields")
        t = {k: z[k] for k in z.files}
    validate(t)
    ids = t["ids"].tolist()
    depths = t["depths"].tolist()
    require(set(ids) == design.truth.keys(), "feature ID set differs from cohort")
    require(fixed_layer is None or fixed_layer in depths, "fixed layer absent")
    require(hashes == [checksum(folds), checksum(archive)], "input changed during loading")
    output.mkdir(parents=True, exist_ok=False)
    put(
        output / "inputs.json",
        serial(
            dict(
                model=model,
                mode=mode,
                depths=depths,
                fixed_layer=fixed_layer,
                fixed_c=fixed_c if fixed_layer is not None else None,
                folds_sha256=hashes[0],
                export_sha256=hashes[1],
                tensor_sha256=sig(t),
                weights_sha256=str(t["weights_sha256"]),
                inputs_sha256=str(t["inputs_sha256"]),
            )
        ),
    )
    path = output / "predictions.csv"
    checks = {}
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=[*PREDICTIONS, "run_id", "posterior_row"], lineterminator="\n"
        )
        writer.writeheader()
        for route in ROUTES:
            for k in range(5):
                run_id = f"{model}.{mode}.{route}.{k}"
                folder = output / run_id
                result = select(
                    ids,
                    t["features"],
                    depths,
                    design.training_view(route, k),
                    route,
                    None,
                    k,
                    fixed=mode == "fixed",
                    out=folder,
                    fixed_layer=fixed_layer,
                    fixed_c=fixed_c,
                )
                checks[run_id] = checksum(folder / "complete.json")
                for pos, (i, label) in enumerate(
                    zip(result["test_ids"], result["predictions"], strict=True)
                ):
                    writer.writerow(
                        dict(
                            mode=mode,
                            model=model,
                            protocol=route,
                            outer=k,
                            item_id=i,
                            prediction=label,
                            run_id=run_id,
                            posterior_row=pos,
                        )
                    )
    put(
        output / "complete.json",
        serial(
            dict(inputs=checksum(output / "inputs.json"), predictions=checksum(path), folds=checks)
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folds", type=Path)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixed-layer", type=int)
    ap.add_argument("--fixed-c", type=float)
    a = ap.parse_args()
    if a.fixed_c is not None and a.fixed_layer is None:
        ap.error("--fixed-c requires --fixed-layer")
    evaluate(
        a.folds,
        a.archive,
        a.output,
        a.model,
        fixed_layer=a.fixed_layer,
        fixed_c=0.1 if a.fixed_c is None else a.fixed_c,
    )


if __name__ == "__main__":
    main()
