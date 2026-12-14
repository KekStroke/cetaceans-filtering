"""SSL source register and digital support checks, independent of downstream labels."""
from __future__ import annotations

from statistics import median

from .io import read, rows, sha256

REGISTER = {
    "BOEM Rockhopper": (
        "BOEM, Cornell and WHOI (2023). Cite the deployment and access date",
        "https://doi.org/10.25921/5zsb-7z22",
        "https://espis.boem.gov/final%20reports/BOEM_2022-074.pdf#page=130",
    ),
    "NOAA SanctSound": (
        "NOAA/Navy SanctSound. Cite the deployment, NCEI and access date",
        "https://www.ncei.noaa.gov/products/passive-acoustic-data",
        "https://www.oceaninstruments.co.nz/wp-content/uploads/2018/04/SoundTrap-500-Spec.pdf#page=2",
        "https://northsearegion.eu/media/17575/wp5-final-report-measurements-guidelines.pdf#page=10",
    ),
    "MBARI Pacific Sound": (
        "MBARI Pacific Sound CC BY 4.0",
        "https://www.mbari.org/data/passive-acoustic-data/",
        "https://docs.mbari.org/pacific-sound/notebooks/data/PacificSound256kHz/",
        "https://oceansonics.com/documents/icListen_UserGuide.pdf#page=20",
    ),
    "DORI-ONC": (
        "Ocean Networks Canada, credit each source DOI (CC BY 4.0). "
        "DORI metadata CC BY 4.0, Nestor et al. (2026). Annotations unused",
        "https://huggingface.co/datasets/DORI-SRKW/DORI-ONC",
        "https://arxiv.org/abs/2602.09295",
    ),
    "Orcasound": (
        "Orcasound CC BY-NC-SA 4.0. Noncommercial research. Check terms before redistribution",
        "https://github.com/orcasound/guide-to-orcasound-sound-files/blob/main/README.md",
    ),
}
SITES = {
    "rpi_port_townsend": (
        1, "Right, equipment changed September 2025. Left channel unreliable later in 2025",
        "https://beta.orcasound.net/listen/port-townsend",
    ),
    "rpi_sunset_bay": (
        0, "Single sensor site. Pisound and CRT S28-06 documented at deployment",
        "https://www.orcasound.net/portfolio/sunset-bay-hydrophone/",
        "https://live.orcasound.net/listen/sunset-bay",
    ),
}


def instrument(r):
    """Distinguish a model-level passband from an individual calibration."""
    family, unit, fs = r["family"], r["recorder"], r["source_header_hz"]
    access, *sources = REGISTER[family]
    passband = None
    note = "sensor response not individually calibrated"
    if family == "BOEM Rockhopper":
        if not unit.startswith("RH") or fs != 197368:
            raise ValueError("Rockhopper deployment")
        passband = 75000
    if family == "NOAA SanctSound" and not unit.startswith("SoundTrap"):
        raise ValueError("unexpected recorder")
    if family == "DORI-ONC":
        meta = r["metadata"]
        if not meta["doi"] or not r["node"].startswith("ONC/"):
            raise ValueError("missing ONC provenance")
        sources.append(meta["doi"])
        if unit.startswith("ICLISTENHF"):
            sources.append("https://oceansonics.com/documents/icListen_UserGuide.pdf#page=20")
        elif unit == "JASCOAMARHYDROPHONEE000186":
            note = "AMAR family only. No unit calibration"
            sources.append("https://clearseas.org/wp-content/uploads/Jasco-Cavitation-Monitoring-Final-Report.pdf#page=94")
        elif unit == "NAXYS_HYD_007":
            note = "Naxys family only. No unit calibration"
            sources.append("https://www.hi.no/en/hi/nettrapporter/toktrapport-en-2024-16")
        else:
            raise ValueError("unrecognized ONC instrument")
    if family == "MBARI Pacific Sound" or unit.startswith("ICLISTENHF"):
        passband = {64000: 25000, 128000: 50000, 256000: 100000}[fs]
    if family == "Orcasound":
        channel, note, *links = SITES[unit]
        if r["channel"] != channel or fs != 48000:
            raise ValueError("site channel mismatch")
        sources.extend(links)
    return dict(access=access, redistribution="IDs and acquisition recipe only", sources=sources, note=note,
                passband_hz=passband, response="nominal" if passband else "unknown")


def screen(r, measured):
    """A rolloff flag triggers review. A quiet event does not establish a cutoff."""
    if (r["parent_id"] != measured["id"] or r["master_sha256"] != measured["sha"]
            or measured["rate"] != 32000 or measured["stratum"] != r["stratum"]
            or measured["role"] != r["split"] or measured["collection"] != "ssl"):
        raise ValueError("spectrum input mismatch")
    info = instrument(r)
    # 99th percentile in 500 Hz bands measured over the retained block.
    # Require support through the nominal 32 kHz condition's transition region.
    levels = measured["upper_db"]
    if len(levels) != 32:
        raise ValueError("expected 32 spectral bins")
    tail = median(levels[28:31])
    base = median(levels[2:6])
    drop = max(median(levels[i-2:i])-median(levels[i:i+2]) for i in range(4, 30))
    reasons = []
    if measured["frames"] == measured["silence"] or measured["clipped_input"] or r["clipped"]:
        reasons.append("silence_or_overload")
    if tail < -140 or tail-base < -65 or drop > 40:
        reasons.append("review_possible_rolloff")
    ceiling = min(r["source_header_hz"], 2*info["passband_hz"] if info["passband_hz"] else r["source_header_hz"])
    if ceiling < 32000:
        reasons.append("insufficient_ceiling")
    evidence = dict(scope="delivered digital channel. Sensor calibration is separate",
                    edge_dbfs=tail, relative_db=tail-base, steepest_db=drop,
                    nominal_edges_dbfs=[levels[i] for i in (6, 14, 30)])
    return dict(**info, source_ceiling_hz=ceiling, eligible_max_hz=None if reasons else 32000,
                exclusion_reason=reasons, bandwidth_evidence=evidence)


def reviewed_spectra(inputs, records, allow_missing=False):
    results, receipts = {}, {}
    for path in inputs:
        summary = read(path/"spectra.json")
        if summary["bin_hz"] != 500 or sha256(path/"spectra.jsonl") != summary["spectrum"]:
            raise ValueError("spectrum receipt")
        receipts[path.name] = sha256(path/"spectra.json")
        for r in rows(path/"spectra.jsonl"):
            p = r["id"]
            if p in results:
                raise ValueError("repeated measurement " + p)
            results[p] = screen(records[p], r)
    if not allow_missing and set(results) != set(records):
        raise ValueError("spectra coverage")
    return results, receipts


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .calendar_check import audit
    from .collection import plan
    from .io import log, save, write_rows

    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    opt = parser.parse_args()
    report, data, links, issues = audit(plan(opt.plan), opt.root, partial=True)
    decisions, receipts = reviewed_spectra(opt.inputs, data, allow_missing=True)
    review = [dict(id=k, stratum=data[k]["stratum"], reason=v["exclusion_reason"],
                   evidence=v["bandwidth_evidence"])
              for k, v in decisions.items() if v["exclusion_reason"]]
    save(opt.out/"evidence.json", dict(files=len(decisions), receipts=receipts,
                                      review=review, calendar=report, issues=issues))
    write_rows(opt.out/"eligibility.jsonl", (dict(id=k, **v) for k, v in decisions.items()))
    log("support", files=len(decisions), review=len(review), conflicts=len(issues))
