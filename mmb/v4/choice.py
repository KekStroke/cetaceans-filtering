"""Descriptive loss from choosing a frozen encoder on a different task."""

from __future__ import annotations

import argparse
import os
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from mmb.io import log, read, save, sha256
from mmb.ranking import BASE, compare, ranks

EXTENDED = BASE | {"eat", "birdaves"}
TEMPORAL = EXTENDED | {"openwhistle", "ocean2", "aves2bio", "aves2all", "aves2sl"}
ALL = TEMPORAL | {"perch_v2_2", "bird", "gmwm"}
PANELS = dict(base=BASE, extended=EXTENDED, temporal=TEMPORAL, all=ALL)
WHISTLES = ("balanced", "unbalanced", "binary")


def choose(names, scores):
    """Prefer larger metrics. A tied selector draws uniformly over all winners."""
    if len(names) < 2 or len(set(names)) != len(names) or len(scores) < 2:
        raise ValueError("need distinct encoders and at least two tasks")
    scores = {task: np.asarray(value, dtype=float) for task, value in scores.items()}
    for v in scores.values():
        if v.shape != (len(names),) or not np.all(np.isfinite(v) & (v >= 0) & (v <= 1)):
            raise ValueError("incomplete or invalid task")
    best = {k: np.flatnonzero(v == v.max()) for k, v in scores.items()}
    winners = {k: [names[i] for i in ids] for k, ids in best.items()}
    places = {k: ranks(v, descending=True) for k, v in scores.items()}
    ordered, pairs = [], []
    for a, b in permutations(scores, 2):
        idx = best[a]
        achieved = float(scores[b][idx].mean())
        top = float(scores[b].max())
        ordered.append(
            dict(
                selector=a,
                target=b,
                chosen=winners[a],
                best=winners[b],
                transferred=achieved,
                maximum=top,
                place=float(places[b][idx].mean()),
                gap_pp=100 * float((top - scores[b][idx]).mean()),
            )
        )
    for a, b in combinations(scores, 2):
        pairs.append(dict(left=a, right=b, **compare(scores[a], scores[b])))
    return dict(names=names, choices=ordered, agreement=pairs, winners=winners)


def sealed(root, filename, key):
    evidence = read(root / "verified.json")
    expected = evidence[key]
    if sha256(root / filename) != expected:
        raise ValueError("score file changed")
    return read(root / filename), expected


def run(encoder, whistle, out):
    primary, sha = sealed(encoder, "ranking.json", "scores")
    secondary, wh = sealed(whistle, "comparisons.json", "summary")
    if primary["dry"] or set(primary["models"]) != ALL:
        raise ValueError("complete roster required")
    body = {}
    for panel, group in PANELS.items():
        names = sorted(group)
        if set(primary["species"][panel]["names"]) != group:
            raise ValueError("different species panel")
        tasks = ["pcm_f32", "linked"]
        if panel != "all":
            tasks.extend(["D", "W"])
        scores = {k: [primary["models"][n]["metrics"][k]["value"] for n in names] for k in tasks}
        for t in WHISTLES:
            rows = secondary["panels"][panel]["ranks"][t]
            values = {r["model"]: r["estimate"] for r in rows}
            if len(rows) != len(group) or set(values) != group:
                raise ValueError("different whistle panel")
            scores[t] = [values[n] for n in names]
        body[panel] = choose(names, scores)
    save(
        out / "choices.json",
        dict(
            panels=body,
            exploratory=True,
            comparison="observed maximum on target",
            paired_inference=False,
        ),
    )
    save(out / "verified.json", dict(encoder=sha, whistle=wh, sha256=sha256(out / "choices.json")))
    log("choices_complete", panels=len(body), errors=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", type=Path)
    parser.add_argument("whistle", type=Path)
    args = parser.parse_args()
    run(args.encoder, args.whistle, Path(os.environ["MMB_OUT"]))
