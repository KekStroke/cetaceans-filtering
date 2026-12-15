"""Reconstruct v4 panels from sealed predictions, with cross-task paired ranks.

Internal use only. The open-task sensitivity excludes both owner components.
The published-data and historical reference conditions never alter the base ranks.
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from mmb import aggregate as agg
from mmb.io import log, read, rows, save, sha256, write_rows
from mmb.ranking import (
    COMPONENTS,
    compare,
    order,
    positions,
    ranks,
    validate_roster,
)
from mmb.uncertainty import finite, interval, ratio

REFERENCE = ("openwhistle", "ocean2", "aves2bio", "aves2all", "aves2sl")
CLIPS = ("gmwm", "bird", "perch_v2_2")
EXTEND = ("birdaves", "eat")


def describe(x, samples):
    leave = x[1 : samples.boot]
    good = leave[np.isfinite(leave)]
    return dict(
        value=finite(x[0]),
        minimum=finite(good.min()) if len(good) else None,
        maximum=finite(good.max()) if len(good) else None,
        omitted=len(leave),
        leave_defined=len(good),
        **interval(x[samples.boot :]),
    )


def variable_tau(x, y):
    """Kendall tau-b for each pair of paired bootstrap estimates; exclude undefined rows."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("paired arrays required")
    i, j = np.triu_indices(x.shape[1], 1)
    a, b = (np.sign(v[:, i] - v[:, j]) for v in (x, y))
    norm = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return ratio((a * b).sum(1), norm)


def profile(names, matrix, samples, descending=True):
    r = ranks(matrix, descending=descending)
    positional = positions(names, r[1 : samples.boot], r[samples.boot :])
    return [
        dict(p, place=float(r[0, i]), estimate=finite(matrix[0, i]))
        for i, p in enumerate(positional)
    ]


def species(root, name, ref, samples, hashes):
    out, evidence = {}, {}
    for split in ("linked", "pcm_f32"):
        path = Path(root[split]) / name / split
        lock = read(path / "scores.json")
        if (
            lock["hashes"]["cohort"] != hashes["species"]
            or lock["hashes"]["splits"] != hashes["species_" + split]
            or len(lock["classes"]) != 29
            or lock["grouping"] != split
            or lock["model"] != name
        ):
            raise ValueError("species split or roster mismatch")
        pred = agg.verified(path / "predictions.jsonl", lock["hashes"]["predictions"])
        aligned = agg.keyed(rows(pred), ref)
        ix = samples.index["W"]
        table = np.zeros((len(ix), 29, 3))
        labels = {k: i for i, k in enumerate(lock["classes"])}
        assignments = {}
        for uid, p in aligned.items():
            r = ref[uid]
            if p["label"] != r["label"] or p["group"] != r["joint"]:
                raise ValueError("species alignment")
            if assignments.setdefault(r[split], p["fold"]) != p["fold"]:
                raise ValueError("cross-fold duplicate group")
            a, b = labels[p["label"]], labels[p["predicted"]]
            if np.argmax(p["p"]) != b or not np.isclose(sum(p["p"]), 1):
                raise ValueError("class order")
            g = ix[p["group"]]
            table[g, a, 0] += a == b
            table[g, a, 1] += 1
            table[g, b, 2] += 1
        counts = samples.total("W", table)
        tp, actual, called = counts.transpose(2, 0, 1)
        acc = ratio(tp.sum(1), actual.sum(1))
        macro = ratio(2 * tp, actual + called).mean(1)
        macro[(actual == 0).any(axis=1)] = np.nan
        if not np.allclose(
            [acc[0], macro[0]],
            [lock["scores"]["accuracy"], lock["scores"]["macro_f1"]],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("species recomputation")
        out[split] = acc
        out[split + "_macro"] = macro
        evidence[split] = dict(
            species=sha256(path / "scores.json"),
            selection=lock["selected"],
            by_class=lock["by_class"],
            fold_groups=len(assignments),
        )
    out["clip_gap"] = out["pcm_f32"] - out["linked"]
    out["macro_gap"] = out["pcm_f32_macro"] - out["linked_macro"]
    return out, evidence


def click_rows(name, source, stamps):
    folder, temporal = Path(source["score"]), Path(source["timing"])
    meta = read(folder / "scored.json")
    night = list(rows(agg.verified(folder / "night.jsonl", meta["night"])))
    stream = list(rows(agg.verified(folder / "scores.jsonl", meta["scores"])))
    data = {}

    def eligible(r, side):
        return (
            r["nms"] == "main"
            and r["layer"] == "selected"
            and r["head"] == "common"
            and r["source"] == side
        )

    for side, cohort, n in (("D", "W38", 3), ("W", "D8", 30)):
        cells = sorted(
            (
                r
                for r in stream
                if eligible(r, side)
                and r["role"] == "transfer"
                and r["cohort"] == cohort
                and r["tol"] == agg.MAIN
            ),
            key=lambda r: (r["rotation"], r["seed"]),
        )
        alarms = sorted(
            (r for r in night if eligible(r, side)), key=lambda r: (r["rotation"], r["seed"])
        )
        if len(cells) != n or len(alarms) != n:
            raise ValueError("incomplete predictions")
        reports = []
        for r, z in zip(cells, alarms):
            if (r["rotation"], r["seed"]) != (z["rotation"], z["seed"]) or not z["hours"] > 0:
                raise ValueError("night roles")
            reports.append(
                dict(
                    r["counts"],
                    ap=r["sensitivity_ap"],
                    alarms=z["alarms"],
                    far=z["far_per_hour"],
                    hours=z["hours"],
                    rotation=r["rotation"],
                    seed=r["seed"],
                )
            )
        values = {}
        for key in (
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "ap",
            "far",
            "alarms",
            "hours",
            "duplicates",
        ):
            v = [r[key] for r in reports if r[key] is not None]
            values[key] = dict(
                mean=float(np.mean(v)) if v else None,
                n=len(v),
                low=float(min(v)) if v else None,
                high=float(max(v)) if v else None,
            )
        data[side] = dict(values=values, runs=reports)
    measured = read(temporal / "measured.json")
    frozen = read(agg.verified(temporal / "frozen.json", measured["frozen"]))
    if (
        measured["model"] != name
        or frozen["cohort"] != measured["cohort"]
        or stamps.setdefault("timing", measured["cohort"]) != measured["cohort"]
    ):
        raise ValueError("incomparable timing cohort")
    timing = list(rows(agg.verified(temporal / "scores.jsonl", measured["scores"])))
    data.update(
        timing=timing,
        axis=frozen["axis"],
        fit=meta["source"],
        predicted=meta["inputs"],
        score=sha256(folder / "scored.json"),
        geometry=frozen["offsets"],
        paired=frozen["paired"],
    )
    return data


def field_extra(folder, name):
    dest = Path(folder) / name
    scores = {}
    for mode in ("A", "B", "C"):
        if not (dest / mode).is_dir():
            continue
        stats = []
        for seed in agg.SEEDS:
            p = dest / mode / str(seed) / "score.json"
            receipt = read(p)
            if not receipt["internal_only"] or (receipt["seed"], receipt["mode"]) != (seed, mode):
                raise ValueError("field calibration mode")
            a = receipt["full"]
            stats.append(
                dict(
                    seed=seed,
                    O=a["O"]["f1"],
                    AP=a["O"]["ap"],
                    K=a["K"]["macro_f1"],
                    precision=a["O"]["precision"],
                    recall=a["O"]["recall"],
                    digest=sha256(p),
                )
            )
        scores[mode] = stats
    return scores


def component_comparisons(values, names, keys, samples):
    table = []
    for a, b in combinations(keys, 2):
        x, y = (np.stack([values[n][k] for n in names], 1) for k in (a, b))
        t = variable_tau(x, y)
        comparison = compare(x[0], y[0])
        if comparison["tau_b"] is not None and not np.isclose(comparison["tau_b"], t[0]):
            raise ValueError("tau-b mismatch")
        table.append(dict(left=a, right=b, **comparison, uncertainty=describe(t, samples)))
    return table


def panel(names, measurements, variants, samples, reference=False):
    if not reference:
        validate_roster(names)
    elif len(set(names)) != len(names):
        raise ValueError("duplicate roster")
    m = np.stack([np.stack([measurements[n][k] for k in COMPONENTS], -1) for n in names], 1)
    if not np.isfinite(m[0]).all():
        raise ValueError("missing point estimate cannot be ranked")
    base_rank, total, first = order(m)
    a, public, open_rank = order(m, False)
    result = dict(
        names=names,
        reference=reference,
        internal_only=True,
        base=profile(names, total, samples, False),
        open_tasks=profile(names, public, samples, False),
        components={
            n: {k: float(v) for k, v in zip(COMPONENTS, base_rank[0, i])}
            for i, n in enumerate(names)
        },
        variations={},
        correlations=component_comparisons(measurements, names, (*COMPONENTS, "pcm_f32"), samples),
    )
    for key in (
        "native",
        "event_ap",
        "strict",
        "control37",
        "clips",
        "time_ap",
        "K10",
        "without_field",
    ):
        alt = m[0].copy()
        for i, n in enumerate(names):
            if key in ("native", "event_ap", "strict", "control37"):
                alt[i, :2] = [variants[n][side + "_" + key] for side in ("D", "W")]
            elif key == "time_ap":
                alt[i, 2] = variants[n]["time_ap"]
            elif key == "K10":
                alt[i, 4] = measurements[n]["K10"][0]
            elif key == "clips":
                alt[i, 3] = measurements[n]["pcm_f32"][0]
        _, score, rank = order(alt, key != "without_field")
        result["variations"][key] = dict(
            compare(first[0], rank), ranks=rank.tolist(), scores=score.tolist()
        )
    result["strict_vs_control37"] = compare(
        result["variations"]["control37"]["ranks"], result["variations"]["strict"]["ranks"]
    )
    if not np.allclose(result["variations"]["without_field"]["ranks"], open_rank[0]):
        raise ValueError("public task ranks")
    return result


def run(cfg, out):
    if cfg.get("scope") != "internal_full_file_sensitivity":
        raise ValueError("owner-authorized internal analysis only")
    base, hashes, ref, groups = agg.role_data(Path(cfg["roles"]))
    samples = agg.Samples(groups)
    names = list(cfg["species"])
    required = [*base, *EXTEND, *REFERENCE, *CLIPS]
    complete = not cfg.get("dry", False)
    if complete and (
        set(names) != set(required)
        or set(cfg["clicks"]) != set(required) - set(CLIPS)
        or set(cfg["field"]) != set(names)
    ):
        raise ValueError("unexpected eligibility matrix")
    values, variants, report, stamps = {}, {}, {}, {}
    log("ranking_begin", names=names, scope=cfg["scope"], bootstrap=10000)
    for n in names:
        s, provenance = species(cfg["species"][n], n, ref["S"], samples, hashes)
        info = dict(origin=provenance)
        values[n] = dict(s, S=s["linked"])
        variants[n] = {}
        if n in cfg["field"]:
            site = cfg["field"][n]
            f = agg.field(Path(site), n, ref["A"], samples)
            info["site"] = field_extra(site, n)
            variants[n]["time_ap"] = f["AP"]
            for k in ("O", "K", "K10"):
                values[n][k] = f[k]
            for k in ("O", "K"):
                actual = np.mean([r[k] for r in info["site"]["A"]])
                if not np.isclose(actual, f[k][0], atol=1e-10):
                    raise ValueError("field mismatched reconstruction")
        if n in cfg["clicks"]:
            inputs = cfg["clicks"][n]
            measurements, grid, heads = agg.clicks(inputs, n, ref, samples, hashes)
            info.update(clicks=click_rows(n, inputs, stamps), resolution=grid, heads=heads)
            for k, v in measurements.items():
                if k in ("D", "W"):
                    values[n][k] = v
                else:
                    variants[n][k] = v
        info.update(
            metrics={k: describe(v, samples) for k, v in values[n].items()}, variants=variants[n]
        )
        report[n] = info
        log("recomputed", model=n, errors=0)
    body = dict(
        models=report,
        panel={},
        species={},
        scope=cfg["scope"],
        coverage="provider completeness assumed for full-file metrics",
        cohort=stamps,
        approved_for_publication=False,
        dry=not complete,
    )
    for tag, members in (
        ("base", base),
        ("extended", [*base, *EXTEND]),
        ("temporal", [*base, *EXTEND, *REFERENCE]),
        ("all", required),
    ):
        if not set(members) <= set(names):
            continue
        body["species"][tag] = dict(
            names=members,
            ranks={
                metric: profile(members, np.stack([values[n][metric] for n in members], 1), samples)
                for metric in ("linked", "pcm_f32", "linked_macro", "pcm_f32_macro")
            },
            sensitivity=component_comparisons(
                values, members, ("linked", "pcm_f32", "linked_macro", "pcm_f32_macro"), samples
            ),
        )
        if tag != "all" and set(members) <= set(cfg["clicks"]) & set(cfg["field"]):
            body["panel"][tag] = panel(
                members, values, variants, samples, reference=tag == "temporal"
            )
    if complete and set(body["panel"]) != {"base", "extended", "temporal"}:
        raise ValueError("missing comparison")
    pairs = []
    for a, b in combinations(names, 2):
        for k in ("D", "W", "S", "linked_macro", "O", "K"):
            if k in values[a] and k in values[b]:
                pairs.append(
                    dict(
                        left=a, right=b, metric=k, **describe(values[a][k] - values[b][k], samples)
                    )
                )
    body["pairs"] = write_rows(out / "paired.jsonl", pairs)
    if "native" in cfg:
        native, details = species(cfg["native"], "openwhistle44", ref["S"], samples, hashes)
        body["openwhistle44"] = dict(
            origin=details,
            metrics={k: describe(v, samples) for k, v in native.items()},
            minus_common={
                k: describe(v - values["openwhistle"][k], samples) for k, v in native.items()
            },
        )
    save(out / "ranking.json", body)
    save(
        out / "verified.json",
        dict(
            roles=sha256(Path(cfg["roles"]) / "roles.json"),
            scores=sha256(out / "ranking.json"),
            pairs=body["pairs"],
            complete=complete,
            names=names,
            panels=list(body["panel"]),
        ),
    )
    log("ranking_complete", panels=list(body["panel"]), errors=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    run(read(args.index), Path(os.environ["MMB_OUT"]))
