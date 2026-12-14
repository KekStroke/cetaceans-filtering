"""Owner-site replay of the benchmark, bandwidth contrasts and paper tables.

The default path starts from predictions. An interrupted publication build can
also reuse the verified panel from mmb.reproduce. Neither path refits a model.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape

import numpy as np
from threadpoolctl import threadpool_limits

from . import aggregate, band_contrasts, band_species, hiceas, internal_report, reproduce
from .io import log, read, rows, save, sha256


def match(actual, expected, what):
    if actual != expected:
        raise ValueError(f"replay mismatch: {what}")


def checked(path, digest):
    match(sha256(path), digest, path.name)
    return path


def verify_panel(folder, index):
    proof = read(folder/"reconstructed.json")
    match(proof["index"], sha256(index), "rebuild manifest")
    digest = sha256(folder/"internal.json")
    match(proof["output"], digest, "rebuilt panel")
    match(read(index)["expected"], digest, "frozen panel")


def species_pairs(roles, controls, primary, final, hz):
    plan, y, tapes = band_species.cohort(roles, controls, hz)
    base = final/"species"/str(hz)
    expected = read(base/"paired.json")["comparisons"]
    results = {}
    for cond in band_species.CONDITIONS[hz]:
        cell = band_species.name(cond)
        path = base/cell
        if hz == 32000 and cond[0] != 8000:
            stamp = read(primary/"primary.json")
            checked(primary/"primary.json", read(base/"reused.json")["sha"])
            path = primary/str(hz)/cell
            checked(path/"evaluation.json", stamp["evaluations"][cell])
        fit = read(path/"evaluation.json")
        data = list(rows(checked(path/"predictions.jsonl", fit["predictions"])))
        match([r["id"] for r in data], plan["ids"], "species IDs")
        match([r["fold"] for r in data], plan["outer"], "species folds")
        match([r["linked"] for r in data], tapes.tolist(), "species tapes")
        match([r["truth"] for r in data], y.tolist(), "species labels")
        match(fit["classes"], plan["classes"], "species classes")
        scores = np.asarray([r["probability"] for r in data])
        if (scores.shape != (len(y), len(plan["classes"])) or not np.isfinite(scores).all()
                or np.any(scores < 0) or not np.allclose(scores.sum(1), 1, rtol=0, atol=1e-6)):
            raise ValueError("invalid species probabilities")
        match(scores.argmax(1).tolist(), [r["prediction"] for r in data], "species prediction")
        results[cell] = scores.argmax(1) == y
    pairs = [(p["left"], p["right"], p["diagonal"]) for p in expected]
    match(len(set(pairs)), 4 if hz == 16000 else 2, "species comparisons")
    actual, _ = band_species.contrasts(sorted(results), results, tapes, pairs)
    match(actual, expected, "species contrasts")
    return actual


def boing_pairs(roles, folder):
    cohort = hiceas.windows(roles, False)
    ids = sorted(k for k, r in cohort.items() if r["role"] == "test")
    predictions = []
    for rate in ("8000", "16000"):
        path = folder/rate
        score = read(path/"score.json")
        data = list(rows(checked(path/"scored.jsonl", score["predictions"])))
        match([r["id"] for r in data], ids, "window IDs")
        for r in data:
            match({k:r[k] for k in cohort[r["id"]]}, cohort[r["id"]], "window metadata")
        prob = np.array([r["probability"] for r in data])
        if not np.all((prob >= 0) & (prob <= 1)):
            raise ValueError("invalid window probabilities")
        predictions.append(prob)
    y = np.array([cohort[i]["label"] for i in ids])
    days = np.array([cohort[i]["group"] for i in ids])
    actual, _ = hiceas.paired(y, *predictions, days)
    expected = read(folder/"paired.json")
    match(actual, {k:v for k, v in expected.items() if k != "draws"}, "HICEAS contrasts")
    return actual


def compare_bands(root, roles, folder, task, out):
    index = folder/"locations.json"
    for entry in read(index).values():
        for path in entry.values():
            if not Path(path).resolve(strict=True).is_relative_to(root):
                raise ValueError("band location outside the approved run")
    band_contrasts.run(roles, index, out, task)
    match(sha256(out/"contrasts.json"), sha256(folder/"contrasts.json"), task+" contrasts")
    return read(out/"contrasts.json")


def contrast_table(transfer, panels):
    def fields(task, measure, n, row, a, b, kind):
        value = row["value"] if "value" in row else row["delta"]
        interval = row["interval"]
        match(interval["defined"]+interval["undefined"], 10000, "resample count")
        return dict(task=task, metric=measure, groups=n, comparison=kind, left=a, right=b,
                    difference=value, low=interval["low"], high=interval["high"],
                    undefined=interval["undefined"], digital_margin=row.get("digital_margin", row.get("verdict")))

    for hz in (32000, 16000):
        for p in transfer[str(hz)]:
            kind = "diagonal" if p["diagonal"] else "fixed_D8"
            yield fields("species_"+str(hz), "accuracy", p["tapes"], p, p["left"], p["right"], kind)
    h = transfer["hiceas"]
    yield fields("HICEAS", "AP", len(h["dates"]), h, "8000", "16000", "diagonal")
    for task in ("click", "mel"):
        match(panels[task]["primary_supported"], False, "point annotations")
        for side, s in panels[task]["conditions"].items():
            for p in s["contrasts"]:
                yield fields(task+"_from_"+side, "conditional_F1_20ms", s["groups"],
                             p, p["left"], p["right"], p["comparison"])
    field = panels["field"]
    for metric, comparisons in field["contrasts"].items():
        for p in comparisons:
            yield fields("owner_A", metric, field["groups"], p, p["left"], p["right"], p["comparison"])


def csv_table(path, records):
    data = list(records)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)

def summarize_night(data, model):
    required = {(tag, seed) for tag in aggregate.TAGS for seed in aggregate.SEEDS}
    seen, exposure, selected = set(), set(), []
    for r in data:
        if (r["head"], r["layer"], r["nms"]) != ("common", "selected", "main"):
            continue
        key = (r["source"]+str(r["rotation"]), r["seed"])
        if key in seen or r["model"] != model or r["files"] != 43 or r["exposure"] != "one_provider_noise_night":
            raise ValueError("invalid background cohort")
        seen.add(key)
        hours, count = r["hours"], r["alarms"]
        if not np.isfinite(hours) or hours <= 0 or (count is not None and (type(count) is not int or count < 0)):
            raise ValueError("invalid background count or exposure")
        exposure.add(hours)
        match(r["far_per_hour"], None if count is None else count/hours, "background rate")
        match(r["poisson95_if_zero"], float(-np.log(.05)/hours) if count == 0 else None, "Poisson bound")
        selected.append(r)
    if seen != required or len(exposure) != 1:
        raise ValueError("missing background fit or changed exposure")
    by_source = {}
    hours, = exposure
    for side in ("D", "W"):
        counts = [r["alarms"] for r in selected if r["source"] == side]
        valid = [n for n in counts if n is not None]
        mean = sum(valid)/len(valid) if valid else None
        by_source[side] = dict(total=len(counts), defined=len(valid), zero=valid.count(0),
                               alarms_mean=mean, far_mean=None if mean is None else mean/hours,
                               far_range=[min(valid)/hours, max(valid)/hours] if valid else None)
    return hours, by_source, selected


def night_products(root, spec, paths, roster, out):
    match(set(spec["night"]), set(roster), "background roster")
    folders = {}
    for model, name in spec["night"].items():
        path = reproduce.location(root, name)
        checked(path/"scored.json", spec["locks"][name+"/scored.json"])
        folders[model] = path
    for task, count in (("click_pairs", 9), ("mel_pairs", 3)):
        locations = read(paths[task]/"locations.json")
        match(len(locations), count, "background conditions")
        for key, loc in locations.items():
            if key in folders or not Path(loc["score"]).resolve().is_relative_to(root):
                raise ValueError("invalid background score directory")
            folders[key] = Path(loc["score"])
    records, summary, exposure = [], {}, set()
    for model, path in sorted(folders.items()):
        stamp = read(path/"scored.json")
        night = checked(path/"night.jsonl", stamp["night"])
        duration, summary[model], details = summarize_night(rows(night), model)
        exposure.add(duration)
        records.extend(details)
    hours, = exposure
    csv_table(out/"night.csv", records)
    save(out/"night.json", dict(hours=hours, files=43, nights=1, fits=summary, coverage_verified=False))


def diagnostic_figure(rankings, timing):
    """Compare the same models down every column. Keep descriptive ranks separate from balanced accuracy."""
    ranks = {(r["model"], r["variant"]):float(r["rank"]) for r in rankings}
    probes = {(r["model"], r["source"]):r for r in timing}
    labels = ["Base", "Native", "Time AP", "Event AP", "Strict", "W37", "Clips", "No field"]
    variants = aggregate.NAMES
    names = sorted({k for k, v in ranks}, key=lambda k:(ranks[k, "base"], k))
    if (len(names) < 2 or len(ranks) != len(rankings) or len(probes) != len(timing)
            or len(ranks) != len(names)*len(labels) or len(probes) != len(names)*2):
        raise ValueError("incomplete figure inputs")
    h = 168 + 38*len(names)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1390" height="{h}" viewBox="0 0 1390 {h}">',
           '<title>Restricted sensitivity ranks and click timing by layer</title>',
           '<rect width="100%" height="100%" fill="white"/><g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, s, size=14, color="#18364a", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}">{escape(str(s))}</text>')

    def cell(x, y, width, label, intensity, channel):
        if not 0 <= intensity <= 1:
            raise ValueError("invalid heatmap value")
        rgb = [round(245 + (c-245)*intensity) for c in channel]
        color = "#"+"".join(f"{c:02x}" for c in rgb)
        svg.append(f'<rect x="{x}" y="{y}" width="{width-2}" height="36" fill="{color}"/>')
        text(x+(width-2)/2, y+23, label, 14, "#ffffff" if intensity > .57 else "#0c2231", "middle")

    text(16, 31, "A   Conditional ranks by evaluation choice", 21)
    text(824, 31, "B   Timing within a 160 ms cell", 21)
    text(16, 61, "Lower rank is better. The base case treats unmarked time as background.", 15)
    text(824, 61, "Dominica to Watkins", 15)
    text(1107, 61, "Watkins to Dominica", 15)
    text(16, 93, "Encoder")
    for i, key in enumerate(labels):
        text(227+79*i, 93, key, 13, anchor="middle")
    for j in range(2):
        for i, pct in enumerate((25, 50, 75, 100)):
            text(855+280*j+68*i, 93, f"{pct}%", 13, anchor="middle")
    for j, model in enumerate(names):
        y = 106+38*j
        text(16, y+23, model)
        for i, key in enumerate(variants):
            place = ranks[model, key]
            cell(188+79*i, y, 79, f"{place:g}", (len(names)-place)/(len(names)-1), (39,82,123))
        for col, side in enumerate("DW"):
            row = probes[model, side]
            for i, key in enumerate(("quarter", "middle", "three_quarter", "last")):
                acc = float(row[key])
                if not 0 <= acc <= 1:
                    raise ValueError("invalid balanced accuracy")
                cell(822+280*col+68*i, y, 68, f"{acc:.3f}", max(0, (acc-.25)/.75), (0,89,80))
    text(16, h-30, "Internal use only. No primary ranking. Ties receive their average rank.", 14)
    text(824, h-30, "Balanced accuracy by depth. Chance level 0.25.", 14)
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"


def rate_figure(records):
    """Paired intervals for the planned diagonal comparisons, preserving task scales."""
    labels = {"species_32000":"Watkins species", "species_16000":"Watkins species", "HICEAS":"HICEAS boing",
              "click_from_D":"Dominica to Watkins", "click_from_W":"Watkins to Dominica"}
    data = [r for r in records if r["task"] in labels and r["comparison"] == "diagonal"]
    match(len(data), 10, "diagonal figure")
    bounds = [100*r[k] for r in data for k in ("low","high","difference")]
    step = next(s for s in (1, 2, 4, 5, 10, 20, 25, 50) if (max([1]+bounds)-min([-3]+bounds))/s < 8)
    lo = int(np.floor(min([-3]+bounds)/step))*step
    hi = int(np.ceil(max([1]+bounds)/step))*step

    def x(v):
        return round(385+532*(v-lo)/(hi-lo), 2)

    a = ['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="600" viewBox="0 0 1220 600">',
         '<title>Lower rate minus higher rate with paired 95% intervals</title>',
         '<rect width="100%" height="100%" fill="white"/><g font-family="DejaVu Sans, sans-serif" fill="#16374a">',
         '<text x="24" y="37" font-size="24">Lower rate minus higher rate, on a 100-point scale</text>',
         '<text x="24" y="68">Accuracy for species, AP for HICEAS and conditional F1 at 20 ms for clicks</text>',
         '<text x="24" y="108">Task</text><text x="256" y="108">Rates, kHz</text>',
         '<text x="1190" y="108" text-anchor="end">Difference [95% interval]</text>']
    for t in range(lo, hi+1, step):
        a += [f'<path d="M{x(t)} 118v396" stroke="#cad5dc"/>',
              f'<text x="{x(t)}" y="108" text-anchor="middle" font-size="13">{t}</text>']
    a.append(f'<path d="M{x(-2)} 118v396" stroke="#a46000" stroke-dasharray="5 4" stroke-width="2"/>')
    for i, r in enumerate(data):
        y = 139+39*i
        left, right, delta = (r[k]*100 for k in ("low","high","difference"))
        color = "#007568" if left > -2 else "#a13c2b" if right < -2 else "#435d77"
        rates = [int(k[1:].split("_")[0])*2 if k.startswith("P") else int(k)//1000
                 for k in (r["left"], r["right"])]
        a += [f'<text x="24" y="{y+5}">{labels[r["task"]]}</text>',
              f'<text x="256" y="{y+5}">{rates[0]} vs {rates[1]}</text>',
              f'<path d="M{x(left)} {y}H{x(right)}" stroke="{color}" stroke-width="4"/>',
              f'<circle cx="{x(delta)}" cy="{y}" r="6" fill="{color}" stroke="white"/>',
              f'<text x="1190" y="{y+5}" text-anchor="end">{delta:+.2f} [{left:+.2f}, {right:+.2f}]</text>']
    a += ['<text x="24" y="554">Dashed line at -2. Intervals crossing or touching it are inconclusive.</text>',
          '<text x="24" y="579">10,000 paired draws of whole groups. Internal use. Full click coverage is unverified.</text>',
          '</g></svg>']
    return "\n".join(a)+"\n"

def render(home, panel, transfer, panels):
    base = home/"benchmark"
    with (base/"timing.csv").open(encoding="utf-8-sig", newline="") as stream:
        timing = list(csv.DictReader(stream))
    ranks = list(rows(panel/"panel_A.jsonl"))
    records = list(contrast_table(transfer, panels))
    match(len(records), 45, "number of contrasts")
    csv_table(home/"bandwidth.csv", records)
    csv_table(home/"ranks_by_variant.csv",
              ({k:r[k] for k in ("variant","model","score","rank")} for r in ranks))
    (home/"diagnostics.svg").write_text(diagnostic_figure(ranks, timing), encoding="utf-8", newline="\n")
    (home/"rates.svg").write_text(rate_figure(records), encoding="utf-8", newline="\n")


def required_locks(paths):
    for key, names in {
        "rebuild": [""],
        "reference": [""],
        "timing": ["audit.json"],
        "perch": ["watkins_species_reference.csv"],
        "field": ["internal_A.json"],
        "nested": ["internal_B.json", "internal_C.json"],
        "controls": ["pack.json"],
        "primary": ["primary.json"],
        "final": ["boing/paired.json", "species/32000/paired.json", "species/16000/paired.json"],
        "click_pairs": ["locations.json", "contrasts.json"],
        "mel_pairs": ["locations.json", "contrasts.json"],
        "field_pairs": ["locations.json", "contrasts.json"],
    }.items():
        for name in names:
            yield (Path(paths[key])/name).as_posix()


def run(a):
    spec = read(a.index)
    if spec["version"] != 1 or spec["internal_only"] is not True:
        raise ValueError("restricted replay manifest required")
    root = a.root.resolve(strict=True)
    paths = {k:reproduce.location(root, name) for k, name in spec["paths"].items()}
    out = a.out.resolve()
    if not out.is_relative_to(root) or out == root:
        raise ValueError("use an empty destination under the approved collection")
    if set(required_locks(spec["paths"])) - spec["locks"].keys():
        raise ValueError("incomplete input digests")
    for name, digest in spec["locks"].items():
        checked(reproduce.location(root, name), digest)
    index = paths["rebuild"]
    cfg = read(index)
    roles = reproduce.location(root, cfg["roles"])
    checked(roles/"roles.json", cfg["role_sha256"])
    support = checked(reproduce.location(root, cfg["support"]["path"]), cfg["support"]["sha256"])
    os.environ.update(MMB_FIELD_SPEC=str(support), MMB_FIELD_SHA=cfg["support"]["sha256"])
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    panel = out/"panel" if a.reuse is None else reproduce.location(root, a.reuse)
    if a.reuse is None:
        reproduce.run(SimpleNamespace(root=root, index=index, out=panel, scratch=a.scratch, workers=a.workers))
    verify_panel(panel, index)
    internal_report.build(SimpleNamespace(panel=panel, out=out/"benchmark",
                                          **{k:paths[k] for k in ("timing","perch","field","nested")}))
    original = read(paths["reference"])
    match(read(out/"benchmark/manifest.json")["outputs"], original["outputs"], "benchmark products")
    with threadpool_limits(limits=1):
        transfer = {str(hz):species_pairs(roles, paths["controls"], paths["primary"], paths["final"], hz)
                    for hz in (32000, 16000)}
        transfer["hiceas"] = boing_pairs(roles, paths["final"]/"boing")
        save(out/"transfer.json", transfer)
        panels = {task:compare_bands(root, roles, paths[task+"_pairs"], task, out/task)
                  for task in ("mel", "field", "click")}
    night_products(root, spec, paths, cfg["clicks"], out)
    render(out, panel, transfer, panels)
    files = ["benchmark/manifest.json", "diagnostics.svg", "rates.svg", "ranks_by_variant.csv",
             "night.csv", "night.json",
             "bandwidth.csv", "transfer.json", "click/contrasts.json", "field/contrasts.json", "mel/contrasts.json"]
    save(out/"verified.json", dict(internal_only=True, index=sha256(a.index), panel=sha256(panel/"internal.json"),
                                   reused=a.reuse is not None, reference=sha256(paths["reference"]),
                                   products={k:sha256(out/k) for k in files}, version=1))
    log("verified_replay", digest=sha256(out/"verified.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "index", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reuse", help="Verified mmb.reproduce directory relative to root")
    run(parser.parse_args())
