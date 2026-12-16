"""Produce paired transfer diagnostics for 160 ms patches and central tokens."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .aggregate import verified
from .io import log, read, rows, save, sha256, write_rows
from .ranking import validate_roster
from .uncertainty import finite, interval

COARSE = ("beats", "oceanbeats", "ssast_patch", "eat")


def csv_table(path, records):
    records = list(records)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return sha256(path)


def metrics(root, name, ref):
    proof = read(root/"measured.json")
    frozen = read(verified(root/"frozen.json", proof["frozen"]))
    verified(root/"predictions.npy", frozen["predictions"])
    verified(root/"paired.jsonl", frozen["cohort"])
    if proof["model"] != name or proof["cohort"] != frozen["cohort"]:
        raise ValueError("inconsistent timing metadata")
    for field in ("cohort", "source", "paired"):
        if ref.setdefault(field, frozen[field]) != frozen[field]:
            raise ValueError("intersect physical cells and refit the probes")
    if ref.setdefault("labels", proof["labels"]) != proof["labels"]:
        raise ValueError("different labels")
    coverage = list(rows(verified(root/"coverage.jsonl", proof["coverage"])))
    if len(coverage) != 76 or sum(r["paired"] for r in coverage) != frozen["paired"]:
        raise ValueError("missing WAVs")
    for r in coverage:
        if r["paired"] != r["n0"]+r["n1"]+r["n2plus"] or sum(r["quarters"]) != r["n1"]:
            raise ValueError("inconsistent quarter coverage")
    scores = list(rows(verified(root/"scores.jsonl", proof["scores"])))
    return frozen, coverage, scores


def run(config, out, *, reference_v4=False):
    directions = ["D", "W"]
    names = list(config["clicks"])
    if reference_v4:
        from .ranking import BASE
        from .v4.ranking import EXTEND, REFERENCE
        expected = set(BASE).union(EXTEND, REFERENCE)
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("expected the complete v4 temporal reference set")
    else:
        validate_roster(names)
    coarse = set()
    ref, direct, hashes, context = {}, {}, {}, []
    all_scores = []
    for name in ["beats"] + sorted(set(names)-{"beats"}):
        root = Path(config["clicks"][name]["timing"])
        frozen, coverage, table = metrics(root, name, ref)
        # Classify by the measured time step, including the v4 EAT variants.
        if frozen["axis"][1] == 160_000_000:
            coarse.add(name)
        if name == "beats":
            for wav in coverage:
                context.append(dict(id=wav["id"], known=wav["annotations"], observed=wav["covered"],
                                    single=wav["n1"], zeros=wav["n0"], multiple=wav["n2plus"],
                                    quarters=wav["quarters"], continuous=wav["continuous_donor"],
                                    composite=wav["composite_donor"], excluded=wav["unknown_background"],
                                    reason="no_verified_within_file_background"))
            if any(v["continuous"] or v["composite"] for v in context):
                raise ValueError("eligible context donors require a three-input comparison")
        offset, counts = frozen["offsets"]
        if sum(counts) != frozen["paired"]:
            raise ValueError("offset counts")
        delta = float(np.average(offset, weights=counts)/1e6)
        missing = sum(v["outside"]+v["missing_centers"]+v["unpaired"] for v in coverage)
        for s in directions:
            path = root/(s+"_resampling.npz")
            hashes[name+"/"+s] = sha256(path)
            with np.load(path) as file:
                # Reproduce the per-probe reductions in timing.py bit-for-bit.
                def combine(key):
                    v = file[key]
                    return np.stack([v[:, :, i].mean(1) for i in range(v.shape[2])], 1)

                boot = combine("bootstrap")
                point = combine("estimate")[0]
                null = combine("null")
                check = file["estimate"].mean(1)[0]
                discrepancy = np.abs(point-check)
                if np.nanmax(discrepancy) > 1e-14:
                    raise ValueError("inconsistent rotation means")
                log("reduction_check", model=name, source=s, discrepancy=float(np.nanmax(discrepancy)))
            probes = frozen["probes"] + ["middle_minus_last"]
            if boot.shape != (10000, len(probes)) or null.shape != (1000, len(probes)):
                raise ValueError("unexpected resampling count")
            for j, probe in enumerate(probes):
                select = [r for r in table if r["source"] == s and r["probe"] == probe and r["rotation"] is None]
                if len(select) != 1 or select[0]["estimate"] != finite(point[j]):
                    raise ValueError((name, s, probe, len(select), select[0]["estimate"] if select else None, point[j]))
                row = select[0]
                if name == "beats":
                    direct[s, probe] = point[j], boot[:, j]
                base, sampled = direct[s, probe]
                common = dict(model=name, source=s, target="W37" if s == "D" else "D8", probe=probe,
                              n=row["cells"], files=row["files"], groups=row["groups"],
                              estimate=finite(point[j]), p_greater=row["p_greater"], null=row["permutation_mean"],
                              rotations=row["defined_rotations"], paired_all=frozen["paired"],
                              excluded_geometry_all=missing, offset_ms=delta, vs_beats=finite(point[j]-base),
                              **interval(boot[:, j]))
                contrast = interval(boot[:, j]-sampled)
                common.update({"delta_"+k: v for k, v in contrast.items()})
                common.update({"q"+str(k): u for k, u in enumerate(row["support"])})
                all_scores.append(common)
    if not reference_v4 and coarse != set(names).intersection(COARSE):
        raise ValueError("v3 timing roster or geometry changed")
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for k, data in (
        ("panel_B", (r for r in all_scores if r["model"] in coarse)),
        ("timing_central_token", (r for r in all_scores if r["model"] not in coarse or r["model"] == "beats"))
    ):
        files[k] = csv_table(out/(k+".csv"), data)
    files["context"] = write_rows(out/"context.jsonl", context)
    save(out/"audit.json", dict(inputs=ref, hashes=hashes, outputs=files, models=names,
                                caveat="conditional on one known point; other TOAs may be unlabelled",
                                context="unavailable for isolated point annotations"))
    log("paired_timing", rows=len(all_scores), models=len(names), all_cells=ref["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference-v4", action="store_true")
    opts = parser.parse_args()
    run(read(opts.config), opts.out, reference_v4=opts.reference_v4)
