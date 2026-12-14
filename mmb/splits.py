"""Group identities are computed before any training or predictions."""
from __future__ import annotations

import argparse
import datetime as dt
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from .io import log, read, rows, save, sha256, write_rows
from .prepare import TYPES, require


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        while value != self.parent[value]:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def link(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def fold_ids(labels, groups, n, seed):
    splitter = StratifiedGroupKFold(n, shuffle=True, random_state=seed)
    y, g = np.array(labels), np.array(groups)
    result = np.full(len(y), -1, np.int64)
    missing = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class.*")
        for f, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y, g)):
            require(not (set(g[test]) & set(g[train])), "group leakage")
            require(np.all(result[test] == -1), "duplicate fold")
            result[test] = f
            absent = sorted(set(y[test]) - set(y[train]))
            if absent:
                missing[str(f)] = absent
    require(np.all(result >= 0) and len(set(result)) == n, "incomplete folds")
    return result, missing


def first_fold(labels, groups, n):
    start = 42 if n == 5 else 43
    for seed in range(start, start + 100):
        f, missing = fold_ids(labels, groups, n, seed)
        if seed == start:
            first = (f, seed, missing)
        if not missing:
            return f, seed, {}
        # A class confined to one group cannot enter its validation fold's training set.
        if seed == start and any(len({g for y, g in zip(labels, groups) if y == label}) == 1 for label in set(labels)):
            break
    if n == 5:
        raise ValueError("outer split impossible: missing training support")
    return first


def nested_species(records, grouping):
    labels = np.array([r["label"] for r in records])
    groups = np.array([r[grouping] for r in records])
    outer, seed, missing = first_fold(labels, groups, 5)
    plan = {"outer": outer.tolist(), "seed": seed, "missing": missing, "inner": [],
            "ids": [r["id"] for r in records], "grouping": grouping}
    for i in range(5):
        mask = outer != i
        inner, inner_seed, missing = first_fold(labels[mask], groups[mask], 3)
        full = np.full(len(labels), -1, int)
        full[mask] = inner
        plan["inner"].append(dict(fold=full.tolist(), seed=inner_seed, missing=missing))
    return plan


def link_watkins(species, clicks):
    union, joint = Groups(), Groups()
    for r in species:
        union.link("t:" + r["tape"], "d:" + r["pcm_f32"])
    for r in species:
        r["linked"] = union.find("t:" + r["tape"])
        joint.link("t:" + r["tape"], r["linked"])
    sources = {Path(r["path"]).stem: r for r in species}
    for r in clicks:
        if r["archive"] != "W":
            continue
        parent = r["parent"]
        match = sources.get(Path(parent["path"]).stem)
        if match:
            require(match["pcm_f32"] == parent["pcm_f32"] or match["sha256"] == parent["sha256"],
                    "Watkins archive identity conflict")
            joint.link("date:" + r["group"], "t:" + match["tape"])
    for r in species:
        r["joint"] = joint.find("t:" + r["tape"])
    for r in clicks:
        if r["archive"] == "W":
            r["joint"] = joint.find("date:" + r["group"])


def recording_day(name):
    """Only parse explicit dates. Shortened or ambiguous stems remain quarantined."""
    match = re.fullmatch(r"(?:K\d+-|noise-orca|noise-)_Kam(?:ch)?_(20\d{2})_(.+)_\d+_\d+(?: \(\d+\))?", name)
    if not match:
        return None
    year = int(match[1])
    token = match[2]
    try:
        if re.fullmatch(r"\d{8}", token):
            dt.time(int(token[4:6]), int(token[6:]))
            d = dt.date(year, int(token[2:4]), int(token[:2]))
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", token):
            d = dt.date.fromisoformat(token)
        elif re.fullmatch(r"\d{2}-\d{2}-\d{3}", token):
            d = dt.date(year, int(token[:2]), int(token[3:5]))
        elif re.fullmatch(r"\d{6}-\d{3}", token) and token[:2] == str(year)[2:]:
            d = dt.date(year, int(token[2:4]), int(token[4:6]))
        elif re.fullmatch(r"August\d{1,2}", token):
            d = dt.date(year, 8, int(token[6:]))
        else:
            return None
        return d.isoformat() if d.year == year else None
    except ValueError:
        return None


def catalogue(records):
    groups = Groups()
    origins, derived, rejected, conflicts = {}, [], [], set()
    pcm_to_class = defaultdict(set)
    for r in records:
        name = r["original"]
        day = recording_day(name)
        if day:
            groups.link("day:" + day, "pcm:" + r["pcm_f32"])
            pcm_to_class[r["pcm_f32"]].add(r["label"])
            origins[name] = dict(r, day=day)
        elif re.match(r"^K\d+-_t+Kam", name):
            derived.append(r)
        else:
            rejected.append([r["id"], "no_verified_day"])
    chosen = []
    by_pcm = {}
    aliases = {}
    for name, r in origins.items():
        fingerprint = r["pcm_f32"]
        if len(pcm_to_class[fingerprint]) != 1:
            conflicts.add(fingerprint)
            rejected.append([r["id"], "conflicting_label"])
            continue
        if fingerprint in by_pcm:
            aliases[name] = by_pcm[fingerprint]
            rejected.append([r["id"], "duplicate"])
            continue
        by_pcm[fingerprint] = aliases[name] = r
        r["group"] = groups.find("day:" + r["day"])
        r["parent"] = r["id"]
        r["version"] = "original"
        chosen.append(r)
    chosen.sort(key=lambda r: r["path"])
    folds, missing = fold_ids([r["label"] for r in chosen], [r["group"] for r in chosen], 5, 42)
    counts = defaultdict(Counter)
    for i, r in enumerate(chosen):
        role = ("calibration", "dev", "train", "train", "train")[folds[i]]
        r.update(fold=int(folds[i]), role=role)
        counts[role][r["label"]] += 1
    missing_by_role = {role: sorted(set(TYPES + ["noise"]) - counts[role].keys())
                       for role in ("calibration", "dev", "train")}
    n_original = len(chosen)
    for r in derived:
        raw = re.sub(r"-_t+Kam", "-_Kam", r["original"])
        candidates = {aliases[raw[:-k]]["id"]: aliases[raw[:-k]] for k in range(1, 7)
                      if raw[-k:].isdigit() and raw[:-k] in aliases}
        if len(candidates) != 1:
            rejected.append([r["id"], "uncertain_derivative"])
            continue
        parent = next(iter(candidates.values()))
        r.update(parent=parent["id"], group=parent["group"], fold=parent["fold"],
                 role=parent["role"], version="derived")
        if parent["role"] != "train" or r["pcm_f32"] in by_pcm or r["pcm_f32"] in conflicts:
            rejected.append([r["id"], "held_out_or_duplicate", r["parent"], r["group"]])
            continue
        by_pcm[r["pcm_f32"]] = r
        chosen.append(r)
    return chosen, rejected, dict(original=n_original, augmented=len(chosen)-n_original,
                                  total=len(records), rejected=len(rejected), counts=counts,
                                  missing=missing_by_role, unsupported_folds=missing,
                                  groups=len(set(r["group"] for r in chosen)))


def run(source, out):
    require(sklearn.__version__ == "1.2.2", "use the protocol's sklearn version")
    meta = read(source / "cohorts.json")
    data = {}
    for name in ("clicks", "species", "field", "clips", "hiceas"):
        path = source / f"{name}.jsonl"
        require(sha256(path) == meta[name]["sha256"], "changed protected cohort")
        data[name] = list(rows(path))
    out.mkdir(parents=True, exist_ok=True)
    link_watkins(data["species"], data["clicks"])
    report = {}
    data["clips"], reject, report["catalogue"] = catalogue(data["clips"])
    write_rows(out / "quarantine.jsonl", reject)
    log("catalogue", **report["catalogue"])
    for name, cohort in data.items():
        report[name] = write_rows(out / (name + ".jsonl"), cohort)
    for group in ("linked", "pcm_f32"):
        split = nested_species(data["species"], group)
        path = out / ("species_" + group + ".json")
        save(path, split)
        report["species_" + group] = sha256(path)
        log("split", grouping=group, outer=split["seed"], inner=[r["seed"] for r in split["inner"]],
            missing=[r["missing"] for r in split["inner"]])
    for hz in (16000, 32000):
        sub = [r for r in data["species"] if r["rate"] >= hz]
        try:
            split = nested_species(sub, "linked")
            path = out / f"species_header_{hz}.json"
            save(path, split)
            report[path.name] = sha256(path)
        except ValueError as e:
            report[f"unsupported_{hz}"] = str(e)
    report["coverage"] = "points only; full-WAV negatives are an explicit sensitivity assumption"
    report["internal_only"] = True
    report["sklearn"] = sklearn.__version__
    save(out / "roles.json", report)
    log("done", sha=sha256(out / "roles.json"), coverage=report["coverage"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.source, args.out)
