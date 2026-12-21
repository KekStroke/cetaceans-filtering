"""Read declared folds and score complete paired predictions without refitting.

No audio, labels, cached tensors or trained models are distributed with this module.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

ROUTES = ("C5", "T5", "J5")
FOLDS = (
    "protocol",
    "item_id",
    "label",
    "group_id",
    "joint_id",
    "outer",
    *(f"inner{k}" for k in range(5)),
)
PREDICTIONS = ("mode", "protocol", "model", "item_id", "outer", "prediction")


def require(ok, message: str):
    if not ok:
        raise ValueError(message)


def checksum(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path: Path, fields: Sequence[str]) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        require(
            len(set(cols)) == len(cols) and set(fields) <= set(cols),
            f"missing or duplicate columns in {path}",
        )
        for row in reader:
            require(
                None not in row and all(row[k] and row[k] == row[k].strip() for k in fields),
                f"{path}:{reader.line_num} invalid field",
            )
            yield row


@dataclass(frozen=True)
class Assignment:
    group: str
    outer: int
    inner: tuple[int, ...]


@dataclass
class Design:
    truth: dict[str, str]
    joint: dict[str, str]
    routes: dict[str, dict[str, Assignment]]

    @classmethod
    def read(cls, path: Path) -> "Design":
        truth, joint = {}, {}
        grouped = {p: {} for p in ROUTES}
        routes = {p: {} for p in ROUTES}
        for r in rows(path, FOLDS):
            p, i, g = r["protocol"], r["item_id"], r["group_id"]
            require(p in routes and i not in routes[p], f"duplicate or unknown route for {i}")
            require(truth.setdefault(i, r["label"]) == r["label"], "truth changed between routes")
            require(
                joint.setdefault(i, r["joint_id"]) == r["joint_id"], "joint changed between routes"
            )
            require(p != "J5" or g == joint[i], "invalid joint group")
            require(r["outer"] in ("0", "1", "2", "3", "4"), "invalid outer fold")
            outer = int(r["outer"])
            inner = tuple(int(r[f"inner{k}"]) for k in range(5))
            require(
                all(x == -1 if k == outer else x in (0, 1, 2) for k, x in enumerate(inner)),
                "invalid inner mask",
            )
            a = Assignment(g, outer, inner)
            cluster = (a, joint[i])
            require(grouped[p].setdefault(g, cluster) == cluster, f"split group in {p}")
            routes[p][i] = a
        require(
            len(set(truth.values())) > 1 and len(set(joint.values())) > 1, "insufficient coverage"
        )
        for p, layout in routes.items():
            require(layout.keys() == truth.keys(), f"cohort mismatch in {p}")
            for k in range(5):
                train = {i for i, a in layout.items() if a.outer != k}
                require(
                    len(train) < len(truth) and {truth[i] for i in train} == set(truth.values()),
                    f"empty fold or unsupported external class in {p}/{k}",
                )
                for j in range(3):
                    fit = {i for i in train if layout[i].inner[k] != j}
                    require(
                        len(fit) < len(train) and len({truth[i] for i in fit}) > 1,
                        f"unusable inner split in {p}/{k}/{j}",
                    )
        # Group identifiers are local to each route. Joining by item is essential
        # even when the two plans happen to use the same fold numbers.
        tape_by_component: dict[str, str] = {}
        for i, clip in routes["C5"].items():
            tape = routes["T5"][i].group
            require(
                tape_by_component.setdefault(clip.group, tape) == tape,
                "a C5 component spans multiple T5 groups",
            )
        return cls(truth, joint, routes)

    def training_view(self, route: str, outer: int):
        """The estimator only receives training targets. The roster is protocol invariant."""
        ids = list(self.truth)
        assignments = self.routes[route]
        return dict(
            ids=ids,
            labels=[self.truth[i] if assignments[i].outer != outer else None for i in ids],
            plans={
                route: dict(
                    groups=[assignments[i].group for i in ids],
                    outer=[assignments[i].outer for i in ids],
                    inner=[dict(fold=[assignments[i].inner[k] for i in ids]) for k in range(5)],
                )
            },
        )


def score(design: Design, predictions: Iterable[dict[str, str]], models: Sequence[str], mode: str):
    """Median of paired model gaps, resampling whole joint groups together."""
    require(mode in ("nested", "fixed"), "invalid mode")
    require(len(models) == len(set(models)) > 0 and all(models), "specify unique models")
    ids = list(design.truth)
    labels = set(design.truth.values())
    hits = {(p, m): {} for p in ROUTES for m in models}
    for row in predictions:
        if row["mode"] != mode or row["model"] not in models:
            continue
        p, m, i = row["protocol"], row["model"], row["item_id"]
        require((p, m) in hits and i in design.truth, f"undeclared route or item {p}/{i}")
        require(i not in hits[p, m], f"duplicate prediction {p}/{m}/{i}")
        require(row["outer"] == str(design.routes[p][i].outer), "incorrect external fold")
        require(row.get("truth", design.truth[i]) == design.truth[i], "wrong truth")
        require(row["prediction"] in labels, "prediction outside vocabulary")
        hits[p, m][i] = int(row["prediction"] == design.truth[i])
    correct = defaultdict(dict)
    for (p, m), values in hits.items():
        require(len(values) == len(ids), f"incomplete predictions {p}/{m}")
        correct[m][p] = sum(values.values())

    units, group = np.unique([design.joint[i] for i in ids], return_inverse=True)
    counts = np.bincount(group).astype(np.int64)
    diff = np.array(
        [[hits["C5", m][i] - hits["T5", m][i] for m in models] for i in ids], dtype=np.int64
    )
    totals = np.zeros((len(units), len(models)), dtype=np.int64)
    np.add.at(totals, group, diff)
    gap = 100 * totals.sum(0) / len(ids)
    rng = np.random.Generator(np.random.PCG64(2027))
    samples = []
    for _ in range(20):
        w = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=500)
        samples.extend(np.median((w @ totals) / (w @ counts)[:, None], axis=1))
    return dict(
        mode=mode,
        models=list(models),
        correct=dict(correct),
        items=len(ids),
        groups=len(units),
        paired_pp=dict(zip(models, gap.tolist())),
        delta_pp=float(np.median(gap)),
        ci95_pp=(100 * np.quantile(samples, [0.025, 0.975], method="linear")).tolist(),
        resampling=dict(
            method="paired cluster percentile", unit="joint_id", replicates=len(samples), seed=2027
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folds", type=Path)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--mode", choices=("nested", "fixed"), default="nested")
    args = ap.parse_args()
    inputs = [args.folds, args.predictions]
    before = [checksum(f) for f in inputs]
    result = score(
        Design.read(args.folds), rows(args.predictions, PREDICTIONS), args.models, args.mode
    )
    require(before == [checksum(f) for f in inputs], "input changed during scoring")
    result.update(folds_sha256=before[0], predictions_sha256=before[1])
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
