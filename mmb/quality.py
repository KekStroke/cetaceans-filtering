"""Internal source-dev annotation check and blind double-reading packet."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, sosfiltfilt

from .io import key, log, rows, save, write_rows


def audit(records, out):
    out.mkdir(parents=True, exist_ok=True)
    packets, reference, report = [], [], []
    selected = {}
    for domain in "DW":
        candidates = [(r["id"], t) for r in records if r["archive"] == domain for t in r["toa_ns"]]
        selected[domain] = set(sorted(candidates, key=lambda v: key("MMB21", "blind", *v))[:100])
    for r in records:
        fs = r["rate"]
        x, rate = sf.read(r["path"], dtype="float32", always_2d=True)
        assert fs == rate
        x = x[:, r["channel"]]
        t = np.array(r["toa_ns"]) / 1e9
        # Fixed energy sanity check. Large transients can be non-whale sounds.
        sos = butter(4, [2000, 14000], btype="bandpass", fs=fs, output="sos")
        z = sosfiltfilt(sos, x)
        step = round(fs / 1000)
        mag = 10*np.log10(1e-16 + (z[:len(z)//step*step].reshape(-1, step)**2).mean(axis=1))
        idx = find_peaks(mag, distance=25, height=np.percentile(mag, 99.9))[0]
        pos = (idx+.5)*step/fs
        if len(t):
            a = np.searchsorted(t, pos)
            dist = np.minimum(abs(t[a.clip(max=len(t)-1)]-pos), abs(t[(a-1).clip(0)]-pos))
            distant = int((dist>.02).sum())
        else:
            distant = None
        report.append(dict(id=r["id"], archive=r["archive"], marked=len(t),
                           transients=len(pos), outside_20ms=distant, rms=float(np.sqrt(np.mean(x*x)))))
        for ns in r["toa_ns"]:
            if (r["id"], ns) not in selected[r["archive"]]:
                continue
            blind = key("M3", "packet", r["id"], ns)
            offset = (40 + int(blind[:6], 16) % 80) * fs // 1000
            left = max(0, min(round(ns*fs/1e9)-offset, len(x)-round(.16*fs)))
            path = out / (blind + ".wav")
            sf.write(path, x[left:left+round(.16*fs)], fs, subtype="FLOAT")
            packets.append(dict(sample_id=blind, direct_pulse_sample=None, uncertain=None))
            reference.append(dict(sample_id=blind, id=r["id"], left=left, rate=fs, toa_ns=ns))
    for reviewer in (1, 2):
        write_rows(out / f"reader{reviewer}.jsonl", sorted(packets, key=lambda r:key(reviewer, r["sample_id"])))
    write_rows(out.parent / "expert_reference.jsonl", reference)
    save(out.parent / "energy_audit.json", report)
    for domain in "DW":
        sub = [r for r in report if r["archive"] == domain]
        log("signal_check", archive=domain, files=len(sub), blind=len(selected[domain]),
            transients=sum(r["transients"] for r in sub), outside=sum(r["outside_20ms"] for r in sub))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    records = [r for r in rows(args.data / "clicks.jsonl") if r.get("role") == "dev" or
               (r["archive"] == "W" and "dev" in r["roles"])]
    audit(records, args.out)
