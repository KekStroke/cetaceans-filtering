"""Reconstruct OpenWhistle metrics and paired effects from prediction receipts.

Every task has its own session index. Weights are shared between systems on
one task only. Cross-task rankings are descriptive since the recordings overlap.
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from mmb.hiceas import weighted_ap
from mmb.io import log, read, rows, save, sha256, write_rows
from mmb.ranking import BASE, compare, positions, ranks
from mmb.uncertainty import ratio

from .paired_ssl import Replicates, macro, planned_pairs

TASKS = {"balanced": (450, 6), "unbalanced": (1253, 10), "binary": (840, 2)}
ARMS = {
    **{"c_" + arm.lower() + seed: arm + seed for arm in ("A", "B", "RMS") for seed in ("17", "29")},
    "beats": "original",
    "d_small": "small",
    "d_full": "full",
    "p_uniform300": "uniform300",
    "p_ranked300": "ranked300",
    "a_uniform": "A",
    "b_active": "B",
}


def align(path, task, rec, cohort):
    """Reject any model-specific filter, label reorder or post-lock head change."""
    pred = path / "predictions.jsonl"
    if (
        read(path / "score.json") != rec
        or sha256(pred) != rec["predictions"]
        or sha256(path / "lock.json") != rec["lock"]
    ):
        raise ValueError("prediction or lock digest")
    lock = read(path / "lock.json")
    if not lock.get("fixed"):
        if lock["test_labels_used"] or sha256(path / "head.npz") != lock["head"]:
            raise ValueError("test selection or changed head")
    if lock.get("cut") != rec.get("cut"):
        raise ValueError("threshold changed after validation")
    data = sorted(rows(pred), key=lambda r: r["id"])
    n, k = TASKS[task]
    key = [(r["id"], r["session"], r["truth"]) for r in data]
    if (
        len(data) != n
        or len(set(r[0] for r in key)) != n
        or len(rec["labels"]) != k
        or cohort.setdefault(task, (key, rec["labels"])) != (key, rec["labels"])
    ):
        raise ValueError("test cohort, label vocabulary or duplicate")
    return np.array([r["truth"] for r in data]), np.array([r["score"] for r in data]), lock


def metrics(y, prob, task, rec, rep):
    n, k = TASKS[task]
    if not np.isfinite(prob).all() or set(y) != set(range(k)):
        raise ValueError("invalid output or support")
    if task == "binary":
        if prob.shape != (n,) or not np.isclose(roc_auc_score(y, prob), rec["auc"]):
            raise ValueError("binary score")
        pred = (prob >= rec["cut"]).astype(int)
    else:
        if prob.shape != (n, k) or (prob < 0).any() or not np.allclose(prob.sum(1), 1):
            raise ValueError("classification probabilities")
        pred = prob.argmax(1)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, pred), 1)
    if not np.array_equal(cm, rec["confusion"]):
        raise ValueError("confusion matrix")

    def count(mask):
        return rep.weights @ np.bincount(rep.group[mask], minlength=rep.n)

    vals = dict(
        accuracy=ratio(count(y == pred), count(np.ones(len(y), bool))),
        macro_f1=macro(y, pred, rec["labels"], rep),
    )
    if task == "binary":
        vals["ap"] = weighted_ap(y, prob, rep.group, rep.weights)
        vals["f1"] = ratio(2 * count((y == 1) & (pred == 1)), count(y == 1) + count(pred == 1))
    for key, v in vals.items():
        if not np.isclose(v[0], rec[key], atol=1e-11, rtol=0):
            raise ValueError("metric mismatch " + key)
    return vals


def contrast(table, left, right, rep):
    return {k: rep.summary(v - table[right][k]) for k, v in table[left].items()}


def effects(scores, rep):
    table = {v: scores[k] for k, v in ARMS.items() if k in scores}
    for arm in ("A", "B", "RMS"):
        a, b = arm + "17", arm + "29"
        if a in table and b in table:
            table[arm + "_mean"] = {k: (v + table[b][k]) / 2 for k, v in table[a].items()}
    return {
        x + "-" + y: contrast(table, x, y, rep)
        for x, y in planned_pairs()
        if x in table and y in table
    }


def roster(name, names, tables, reps):
    scores, panels = {}, {}
    for task, vals in tables.items():
        m = "ap" if task == "binary" else "macro_f1"
        matrix = np.stack([vals[n][m] for n in names], axis=1)
        scores[task] = matrix[0]
        ranking = ranks(matrix, descending=True)
        b = 1 + reps[task].n
        panels[task] = [
            dict(v, place=float(ranking[0, i]), estimate=float(matrix[0, i]))
            for i, v in enumerate(positions(names, ranking[1:b], ranking[b:]))
        ]
    return dict(
        name=name,
        ranks=panels,
        sensitivity=[
            dict(left=x, right=y, **compare(scores[x], scores[y]))
            for x, y in combinations(scores, 2)
        ],
    )


CLIP = {"bird", "gmwm", "perch_v2_2"}


def view_mapping(paths, evidence, pack):
    """Use canonical names only for matched 16 kHz inputs in a combined panel."""
    if not paths:
        return {}
    if set(paths) != CLIP:
        raise ValueError("clip controls must cover all three backends")
    mapping = {}
    for name, versions in paths.items():
        narrow = name + "_16"
        common = Path(versions["common"])
        wide = Path(versions["wide"])
        a = read(common / "receipt.json")
        b = read(wide / "receipt.json")
        if (
            sha256(common / "receipt.json") != evidence[narrow]
            or sha256(wide / "receipt.json") != evidence[name]
            or a["model"] != narrow
            or b["model"] != name
            or a["original"] != 16000
            or b["original"] != 44100
            or a["pack"] != pack
            or a["n"] != 13954
            or any(
                a[k] != b[k]
                for k in ("width", "n", "depths", "pad", "pack", "weights", "version", "rate")
            )
            or a["features"] == b["features"]
        ):
            raise ValueError("model, sample order or input mismatch")
        mapping[narrow] = name
        mapping[name] = name + "_wide"
    return mapping


def rename(table, mapping):
    result = {mapping.get(k, k): v for k, v in table.items()}
    if len(result) != len(table):
        raise ValueError("ambiguous view label")
    return result


def run(roots, out, views=None):
    cohorts, reps, proof, report, ledger = {}, {}, {}, {}, {}
    table = {t: {} for t in TASKS}
    evidence = {}
    for root in roots:
        p = read(root / "whistle_verified.json")
        if sha256(root / "whistle_summary.json") != p["scores"] or any(
            ledger.setdefault(k, p[k]) != p[k] for k in ("roles", "pack")
        ):
            raise ValueError("source hash or version")
        summary = read(root / "whistle_summary.json")
        if set(p["models"]) != set(summary):
            raise ValueError("model manifest")
        proof[root.name] = sha256(root / "whistle_verified.json")
        for model, info in summary.items():
            if model in report:
                raise ValueError("duplicate model")
            report[model] = {}
            evidence[model] = info["evidence"]
            for task, rec in info["scores"].items():
                path = root / "whistles" / model / task
                y, prob, lock = align(path, task, rec, cohorts)
                if task not in reps:
                    reps[task] = Replicates([r[1] for r in cohorts[task][0]])
                rep = reps[task]
                vals = metrics(y, prob, task, rec, rep)
                table[task][model] = vals
                report[model][task] = dict(
                    score=rec,
                    choice=lock.get("choice"),
                    paired={k: rep.summary(v) for k, v in vals.items()},
                )
            log("whistle_rebuilt", model=model, errors=0)
    mapping = view_mapping(views, evidence, ledger["pack"])
    table = {t: rename(block, mapping) for t, block in table.items()}
    report = rename(report, mapping)
    pairs, training = [], {}
    for task, scores in table.items():
        for a, b in combinations(sorted(scores), 2):
            pairs.append(dict(task=task, left=a, right=b, **contrast(scores, a, b, reps[task])))
        training[task] = effects(scores, reps[task])
    panels = {}
    extra = {"birdaves", "eat"}
    temporal = set(BASE) | extra | {"openwhistle", "ocean2", "aves2bio", "aves2all", "aves2sl"}
    for name, models in [
        ("base", set(BASE)),
        ("extended", set(BASE) | extra),
        ("temporal", temporal),
        ("all", temporal | {"bird", "gmwm", "perch_v2_2"}),
    ]:
        if name == "all" and not mapping:
            continue
        if all(models <= set(table[t]) for t in TASKS):
            panels[name] = roster(name, sorted(models), table, reps)
    native = {
        task: contrast(vals, "openwhistle44", "openwhistle", reps[task])
        for task, vals in table.items()
        if {"openwhistle44", "openwhistle"} <= set(vals)
    }
    band = (
        {
            n: {task: contrast(vals, n + "_wide", n, reps[task]) for task, vals in table.items()}
            for n in sorted(CLIP)
        }
        if mapping
        else {}
    )
    digest = write_rows(out / "pairs.jsonl", pairs)
    save(
        out / "comparisons.json",
        dict(
            models=report,
            panels=panels,
            nested=training,
            native=native,
            clip_band=band,
            name_map=mapping,
            origins=proof,
            cohort=ledger,
            pairs=digest,
        ),
    )
    save(
        out / "verified.json",
        dict(
            summary=sha256(out / "comparisons.json"),
            models=list(report),
            sessions={k: v.n for k, v in reps.items()},
            paired_within_task_only=True,
            pairs=len(pairs),
        ),
    )
    log("whistle_paired", models=len(report), pairs=len(pairs), panels=list(panels), errors=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--clip-views", type=Path)
    args = parser.parse_args()
    run(
        args.inputs, Path(os.environ["MMB_OUT"]), read(args.clip_views) if args.clip_views else None
    )
