"""Paired inference for fixed-budget SSL contrasts on identical held-out examples.

Species are resampled by linked recording group, HICEAS by whole dates.
The seed average is an average of independently scored runs, never an ensemble.
Intervals condition on the finite set of fitted models.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from mmb.band_species import weighted
from mmb.hiceas import weighted_ap
from mmb.io import log, read, rows, save, sha256
from mmb.uncertainty import draws, finite, interval


class Replicates:
    """Index zero is the estimate, then leave-one-group-out, then bootstrap."""

    def __init__(self, groups):
        levels, boot = draws(groups)
        self.groups = levels
        self.n = len(levels)
        idx = {g: j for j, g in enumerate(levels)}
        self.group = np.array([idx[g] for g in groups])
        self.weights = np.concatenate(
            [np.ones((1, self.n), np.int32), 1 - np.eye(self.n, dtype=np.int32), boot]
        )

    def summary(self, vector):
        if vector.shape != (len(self.weights),):
            raise ValueError("replicate shape")
        leave = vector[1 : self.n + 1]
        valid = leave[np.isfinite(leave)]
        boot = vector[self.n + 1 :]
        v = boot[np.isfinite(boot)]
        lo, hi = np.percentile(v, [1.25, 98.75]).tolist() if len(v) else (None, None)
        adjusted = dict(low=lo, high=hi, defined=len(v), undefined=len(boot) - len(v))
        return dict(
            estimate=finite(vector[0]),
            ci975=adjusted,
            positive_leave=float(np.mean(leave > 0)),
            ci95=interval(boot),
            groups=self.n,
            smallest_leave_one=finite(valid.min()) if len(valid) else None,
            largest_leave_one=finite(valid.max()) if len(valid) else None,
            defined_leave_one=len(valid),
            fraction_positive=float(np.mean(v > 0)) if len(v) else None,
        )


def macro(y, pred, levels, rep):
    """Strict support for a fixed class roster, without silently dropping classes."""
    k = len(levels)

    def counts(mask, which):
        u = np.zeros((rep.n, k))
        np.add.at(u, (rep.group[mask], which[mask]), 1)
        return rep.weights @ u

    all_rows = np.ones(len(y), bool)
    truth = counts(all_rows, y)
    predicted = counts(all_rows, pred)
    tp = counts(y == pred, y)
    f1 = 2 * tp / np.maximum(1, truth + predicted)
    v = f1.mean(1)
    v[(truth == 0).any(1)] = np.nan
    return v


def load_matched(species, boing, reference, reps):
    s = read(species / "evaluation.json")
    h = read(boing / "score.json")
    p, q = species / "predictions.jsonl", boing / "scored.jsonl"
    if (
        s["predictions"] != sha256(p)
        or h["predictions"] != sha256(q)
        or h["interim"]
        or s["cohort"] != 16000
        or h["band"] != 16000
        or h["lock"] != sha256(boing / "lock.json")
    ):
        raise ValueError("unverified prediction or development split")
    ids = {}
    for tag, path, keys in (
        ("species", p, ("id", "linked", "fold", "truth")),
        ("boing", q, ("id", "group", "wav", "start_s", "role", "label")),
    ):
        records = sorted(rows(path), key=lambda r: r["id"])
        identity = [tuple(r[k] for k in keys) for r in records]
        if len(set(r["id"] for r in records)) != len(records) or identity != reference.setdefault(
            tag, identity
        ):
            raise ValueError(f"unpaired cohort {tag}")
        ids[tag] = records
        if tag not in reps:
            reps[tag] = Replicates([r[1] for r in identity])
    sp, ap = ids["species"], ids["boing"]
    if (
        len(sp),
        reps["species"].n,
        len(s["classes"]),
        len(ap),
        reps["boing"].n,
        sum(r["label"] for r in ap),
    ) != (1235, 106, 21, 1452, 8, 393):
        raise ValueError("wrong support")
    if s["classes"] != reference.setdefault("labels", s["classes"]):
        raise ValueError("species class permutation")
    fold = {}
    for r in sp:
        if r["fold"] != fold.setdefault(r["linked"], r["fold"]):
            raise ValueError("tape leakage")
    if any(r["role"] != "test" for r in ap):
        raise ValueError("HICEAS day role")
    y = np.array([r["truth"] for r in sp])
    pred = np.array([r["prediction"] for r in sp])
    probs = np.array([r["probability"] for r in sp])
    if (
        probs.shape != (len(sp), len(s["classes"]))
        or not np.isfinite(probs).all()
        or not np.allclose(probs.sum(1), 1)
        or not np.array_equal(probs.argmax(1), pred)
    ):
        raise ValueError("bad species probabilities")
    a, b = reps["species"], reps["boing"]
    scores = dict(
        accuracy=weighted(y == pred, a.group, a.weights),
        macro_f1=macro(y, pred, s["classes"], a),
        ap=weighted_ap(
            [r["label"] for r in ap], [r["probability"] for r in ap], b.group, b.weights
        ),
    )
    for key, v in scores.items():
        if not np.isclose(v[0], (h if key == "ap" else s)[key], atol=1e-10, rtol=1e-10):
            raise ValueError(f"metric mismatch {key}")
    return scores, dict(species=s["predictions"], boing=h["predictions"], source=s["source"])


def planned_pairs():
    pairs = [
        ("B", "A"),
        ("original", "A"),
        ("original", "B"),
        ("full", "small"),
        ("ranked300", "uniform300"),
        ("small", "A17"),
        ("full", "A17"),
    ]
    for seed in ("17", "29", "_mean"):
        for a, b in (("B", "A"), ("RMS", "A"), ("B", "RMS")):
            pairs.append((a + seed, b + seed))
        for arm in ("A", "B", "RMS"):
            pairs.append((arm + seed, "original"))
    return pairs


def filter_decision(pair):
    """Two primary tasks, Bonferroni intervals, fixed losses expressed as fractions."""
    tests = {}
    for k in ("accuracy", "ap"):
        effect = pair[k]
        ci = effect["ci975"]
        defined = ci["defined"]
        valid = (
            defined + ci["undefined"] == 10000
            and defined >= 9500
            and effect["estimate"] is not None
        )
        win = (
            bool(effect["estimate"] >= 0.01 and ci["low"] > 0 and effect["positive_leave"] >= 0.8)
            if valid
            else None
        )
        safe = bool(ci["low"] > -0.01) if valid else None
        tests[k] = dict(defined=defined, local_gain=win, loss_excluded=safe)
    verdict = None
    if all(t["local_gain"] is not None for t in tests.values()):
        verdict = bool(
            any(t["local_gain"] for t in tests.values())
            and all(t["loss_excluded"] for t in tests.values())
        )
    return dict(transfer=verdict, tasks=tests)


def compare(roots, out):
    if len(roots) < 2:
        raise ValueError("need two conditions")
    reference, reps, scores, origins = {}, {}, {}, {}
    for name, (sp, h) in roots.items():
        scores[name], origins[name] = load_matched(sp, h, reference, reps)
        log("paired_checked", name=name, errors=0)
    for arm in ("A", "B", "RMS"):
        if {arm + "17", arm + "29"} <= set(scores):
            scores[arm + "_mean"] = {
                k: (v + scores[arm + "29"][k]) / 2 for k, v in scores[arm + "17"].items()
            }

    def summarize(values):
        return {k: reps["boing" if k == "ap" else "species"].summary(v) for k, v in values.items()}

    estimates = {k: summarize(v) for k, v in scores.items()}
    contrasts = {}
    for x, y in planned_pairs():
        if x in scores and y in scores:
            contrasts[x + "-" + y] = summarize({k: v - scores[y][k] for k, v in scores[x].items()})
    if ("ranked300" in scores) != ("uniform300" in scores):
        raise ValueError("incomplete locked comparison")
    if "ranked300" in scores:
        save(out / "filter_decision.json", filter_decision(contrasts["ranked300-uniform300"]))
    save(
        out / "paired.json",
        dict(
            origins=origins,
            estimates=estimates,
            contrasts=contrasts,
            support={k: dict(n=len(v.group), groups=v.n) for k, v in reps.items()},
            uncertainty="paired whole-group bootstrap, conditional on fixed weights and splits",
        ),
    )
    log("paired_complete", n=len(estimates), contrasts=len(contrasts), errors=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument(
        "conditions",
        type=Path,
        nargs="+",
        help="absolute paths to arm roots, each containing U20000",
    )
    opt = parser.parse_args()
    roots = dict(A=(opt.baseline / "species/16000/P8_D8", opt.baseline / "boing/16000"))
    for path in opt.conditions:
        if path.name in roots or not path.is_absolute():
            raise ValueError("duplicate name or relative root")
        p = path / "U20000"
        r = read(p / "verified.json")
        if (
            r["dev"]
            or r["step"] != 20000
            or r["name"] != path.name
            or r["hiceas_receipt"] != sha256(p / "boing/score.json")
            or r["species_receipt"] != sha256(p / "species/evaluation.json")
        ):
            raise ValueError("probe identity")
        name = "B" if path.name == "T16000" else path.name
        if name in roots:
            raise ValueError("duplicate alias")
        roots[name] = (p / "species", p / "boing")
    compare(roots, Path(os.environ["MMB_OUT"]))


if __name__ == "__main__":
    main()
