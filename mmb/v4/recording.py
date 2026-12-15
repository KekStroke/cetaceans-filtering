"""Post hoc diagnostics for recording overlap in grouped species evaluation.

None of the metadata baselines are acoustic models or ranking candidates.
All lookup counts are fit only on the outer training set. No tape identifiers
are written into the summary.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from mmb.band_species import weighted
from mmb.io import log, read, rows, save, sha256
from mmb.species import nested_fold

from .paired_ssl import Replicates, macro


def lookup(keys, labels, train, test):
    """Break local ties by global train frequency, then sorted label index."""
    counts = Counter(int(labels[i]) for i in train)
    groups = {}
    for i in train:
        groups.setdefault(keys[i], Counter())[int(labels[i])] += 1

    def predict(key):
        local = groups.get(key, counts)
        return min(local, key=lambda k: (-local[k], -counts[k], k))

    return np.asarray([predict(keys[j]) for j in test], int)


def flags(records, train, test):
    keys = ("tape", "linked", "pcm_f32", "label")
    seen = {k: {records[i][k] for i in train} for k in keys}
    paired = {(records[i]["tape"], records[i]["label"]) for i in train}
    out = {k: np.array([records[j][k] in seen[k] for j in test]) for k in keys}
    out["same_tape_label"] = np.array(
        [(records[j]["tape"], records[j]["label"]) in paired for j in test]
    )
    return out


def controls(records, plan, y, classes):
    outer = np.asarray(plan["outer"])
    if set(outer) != set(range(5)) or plan["ids"] != [r["id"] for r in records]:
        raise ValueError("wrong external folds")
    features = np.array([min(r["duration_ns"] / 1e9, 3.0) for r in records])[:, None, None]
    lookups = dict(
        majority=[None] * len(y),
        tape=[r["tape"] for r in records],
        format=[(r["rate"], r["channels"], r["encoding"]) for r in records],
    )
    vectors = {k: np.full_like(y, -1) for k in (*lookups, "duration")}
    exposure, folds = {}, []
    for fold in range(5):
        train = np.flatnonzero(outer != fold)
        test = np.flatnonzero(outer == fold)
        seen = flags(records, train, test)
        if seen["pcm_f32"].any() or not seen["label"].all():
            raise ValueError("PCM collision or unseen species")
        if plan["grouping"] == "linked" and (seen["tape"].any() or seen["linked"].any()):
            raise ValueError("tape collision in grouped folds")
        for k, v in seen.items():
            exposure.setdefault(k, np.zeros(len(y), bool))[test] = v
        for k, addresses in lookups.items():
            vectors[k][test] = lookup(addresses, y, train, test)
        sub, p, recipe, _ = nested_fold(fold, features, y, classes, plan, [0])
        if not np.array_equal(test, sub):
            raise ValueError("duration probe changed outer positions")
        vectors["duration"][test] = p.argmax(1)
        folds.append(
            dict(
                fold=fold,
                n=len(test),
                counts={k: int(v.sum()) for k, v in seen.items()},
                selected=recipe["selected"],
                convergence=recipe["optimization"],
            )
        )
    if any(np.any(v < 0) for v in vectors.values()):
        raise ValueError("incomplete controls")
    return vectors, exposure, folds


def run(cfg, out):
    role = Path(cfg["roles"])
    meta = read(role / "roles.json")
    f = role / "species.jsonl"
    if sha256(f) != meta["species"]:
        raise ValueError("changed recording metadata")
    records = list(rows(f))
    labels, y = np.unique([r["label"] for r in records], return_inverse=True)
    codes = {v: i for i, v in enumerate(labels)}
    rep = Replicates([r["joint"] for r in records])
    if (len(y), len(labels), len(set(r["tape"] for r in records))) != (1579, 29, 146):
        raise ValueError("species cohort")

    def measure(pred):
        return dict(
            accuracy=weighted(y == pred, rep.group, rep.weights),
            macro_f1=macro(y, pred, labels, rep),
        )

    def summary(values):
        return {k: rep.summary(v) for k, v in values.items()}

    cases, by_split, origins = {}, {}, {}
    for split in ("linked", "pcm_f32"):
        source = role / ("species_" + split + ".json")
        if sha256(source) != meta["species_" + split]:
            raise ValueError("changed fold assignment")
        plan = read(source)
        vectors, exposure, folds = controls(records, plan, y, len(labels))
        for name, inputs in cfg["species"].items():
            folder = Path(inputs[split]) / name / split
            proof = read(folder / "scores.json")
            pred = folder / "predictions.jsonl"
            if (
                proof["model"] != name
                or proof["hashes"]["cohort"] != meta["species"]
                or proof["hashes"]["splits"] != sha256(source)
                or sha256(pred) != proof["hashes"]["predictions"]
                or name in vectors
            ):
                raise ValueError("unmatched encoder")
            calls = list(rows(pred))
            if len(calls) != len(records) or any(
                r["label"] != c["label"]
                or r["id"] != c["id"]
                or r["joint"] != c["group"]
                or j != c["fold"]
                for r, c, j in zip(records, calls, plan["outer"])
            ):
                raise ValueError("changed prediction order or label")
            vectors[name] = np.array([codes[r["predicted"]] for r in calls])
            origins[name + "/" + split] = sha256(folder / "scores.json")
        by_split[split] = {k: measure(v) for k, v in vectors.items()}
        by_label = {}
        for j, label in enumerate(labels):
            mark = y == j
            by_label[str(label)] = dict(
                n=int(mark.sum()),
                seen=int((mark & exposure["tape"]).sum()),
                correct={k: int((v[mark] == j).sum()) for k, v in vectors.items()},
            )
        strata = {}
        for group, mask in (("seen", exposure["tape"]), ("unseen", ~exposure["tape"])):
            strata[group] = dict(
                n=int(mask.sum()),
                tapes=len({records[i]["tape"] for i in np.flatnonzero(mask)}),
                correct={k: int(np.sum(y[mask] == v[mask])) for k, v in vectors.items()},
            )
        cases[split] = dict(
            folds=folds,
            overlap={k: int(v.sum()) for k, v in exposure.items()},
            strata=strata,
            by_species=by_label,
            estimates={k: summary(row) for k, row in by_split[split].items()},
        )
        log("protocol_diagnostics", split=split, overlaps=cases[split]["overlap"], errors=0)
    diff = {
        n: summary({k: v - by_split["linked"][n][k] for k, v in data.items()})
        for n, data in by_split["pcm_f32"].items()
    }
    save(
        out / "recording.json",
        dict(
            n=len(y),
            classes=len(labels),
            groups=rep.n,
            results=cases,
            gaps=diff,
            inputs=origins,
            exploratory=True,
            inference="conditional on fixed outer predictions",
        ),
    )
    save(
        out / "verified.json",
        dict(scores=sha256(out / "recording.json"), models=list(cfg["species"])),
    )
    log("recording_analysis", models=len(cfg["species"]), errors=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    with threadpool_limits(limits=1):
        run(read(parser.parse_args().config), Path(os.environ["MMB_OUT"]))
