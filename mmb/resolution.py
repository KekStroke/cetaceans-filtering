"""Time quantization with fixed decisions, and subsampling with fresh peak finding."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .click_metrics import suppress
from .events import H, ceilings, logit_threshold, match, peaks
from .uncertainty import draws, interval, ratio

TOLERANCES = (2_500_000, 20_000_000)
FACTORS = (2, 4, 16, 128)


def nearest(t, query):
    if not len(t) or np.any(np.diff(t) <= 0):
        raise ValueError("empty or unordered output grid")
    right = t.searchsorted(query)
    a, b = np.maximum(right-1, 0), np.minimum(right, len(t)-1)
    return np.where(query-t[a] <= t[b]-query, a, b)


def selected(t, z, r, threshold):
    if threshold is None:
        raise ValueError("uncalibrated decisions")
    candidates = peaks(t, z, 0)
    candidates = candidates[z[candidates].astype(np.float64) >= logit_threshold(threshold)]
    return suppress(t, z, candidates, r)


@dataclass(frozen=True)
class Lattice:
    """A single valid interval. Phases use the file origin, never its cropped start."""
    lo: int
    hi: int
    t: np.ndarray
    ref: np.ndarray

    def __post_init__(self):
        if (not 0 <= self.lo < self.hi or self.t.dtype != np.int64 or self.ref.dtype != np.int64
                or any(np.any((v < self.lo) | (v >= self.hi)) for v in (self.t, self.ref))
                or np.any(np.diff(self.t) != H) or np.any(self.t % H != 0)
                or np.any(np.diff(self.ref) < 0)):
            raise ValueError("invalid interval, phase or annotations")

    def phase(self, stride, phase):
        if stride not in FACTORS or not 0 <= phase < stride:
            raise ValueError("invalid regular sampling phase")
        first = int((phase-self.t[0]//H) % stride) if len(self.t) else 0
        return np.arange(first, len(self.t), stride, dtype=np.int64)

    def control(self, centres):
        centres = np.asarray(centres, dtype=np.int64)
        c = centres[(centres >= self.lo) & (centres < self.hi)]
        if np.any(np.diff(c) <= 0):
            raise ValueError("invalid centre sequence")
        return c

    def mask(self, coarse):
        included = bool(len(coarse) and len(self.t))
        return dict(included=included, duration_ns=self.hi-self.lo, reference=len(self.ref),
                    excluded_ns=0 if included else self.hi-self.lo, nodes=len(coarse))


def score(pred, truth, tol):
    tp, fp, fn = match(pred, truth, tol)
    return dict(tp=tp, fp=fp, fn=fn)


def rounded(grid, z, r, threshold, coarse):
    """Never merge equal rounded times or run peak finding a second time."""
    coarse = grid.control(coarse)
    mask = grid.mask(coarse)
    if not mask["included"]:
        return mask, {}
    if z.shape != grid.t.shape:
        raise ValueError("unpaired grid")
    idx = selected(grid.t, z, r, threshold)
    pred = grid.t[idx]
    changed = coarse[nearest(coarse, pred)]
    raw = dict(index=idx, original_ns=pred, rounded_ns=changed, logits=z[idx])
    mask.update(collisions=len(changed)-len(np.unique(changed)), decisions=len(changed),
                scores={str(t):dict(fine=score(pred, grid.ref, t), rounded=score(changed, grid.ref, t),
                                    fine_reach=ceilings(grid.t, grid.ref, t, r)[0],
                                    rounded_reach=ceilings(coarse, grid.ref, t, r)[0]) for t in TOLERANCES})
    return mask, raw


def thinning(grid, z, r, threshold, subset, aligned=None):
    """Re-run the decoder on a strict subset of logits with a fixed radius in ns."""
    subset = np.asarray(subset, dtype=np.int64)
    if np.any(np.diff(subset) <= 0) or np.any(subset < 0) or np.any(subset >= len(grid.t)):
        raise ValueError("not a subsampled grid")
    t = grid.t[subset]
    result = grid.mask(t)
    if not result["included"]:
        return result
    keep = selected(t, z[subset], r, threshold)
    pred = t[keep]
    result["scores"] = {}
    for tol in TOLERANCES:
        single, unique, separated, n = ceilings(t, grid.ref, tol, r)
        sc = score(pred, grid.ref, tol)
        if sc["tp"] > separated or n != len(grid.ref):
            raise AssertionError("decoder exceeds geometric bound")
        result["scores"][str(tol)] = dict(independent=single, unique=unique,
                                          separated=separated, **sc)
    if aligned is not None:
        errors = t-aligned
        result.update(max_error_ns=int(abs(errors).max()), sum_abs_error_ns=int(abs(errors).sum()))
    return result


def analyze(grid, z, radius, threshold, beats=(), phases=True):
    """Use an identical full-file decision list for every rounding comparison."""
    if z.shape != grid.t.shape or not np.isfinite(z).all():
        raise ValueError("logit coverage")
    beats = grid.control(beats)
    report, raw = {}, {}
    for factor in (2, 4, 16, "beats"):
        if factor == "beats" and not len(beats):
            continue
        coarse = beats if factor == "beats" else grid.t[grid.phase(factor, 0)]
        header = f"round_{factor}"
        report[header], data = rounded(grid, z, radius, threshold, coarse)
        if data:
            if not raw:
                raw.update({k:v for k, v in data.items() if k != "rounded_ns"})
            elif not np.array_equal(raw["index"], data["index"]):
                raise ValueError("decisions changed between rounding passes")
            raw[header] = data["rounded_ns"]
    if phases:
        for stride in FACTORS:
            for phase in range(stride):
                k = f"thin_{stride}_{phase}"
                report[k] = thinning(grid, z, radius, threshold, grid.phase(stride, phase))
    if len(beats) and len(grid.t):
        where = nearest(grid.t, beats)
        report["nearest_beats"] = thinning(grid, z, radius, threshold, where, beats)
        raw["beats_offset_ns"] = grid.t[where]-beats
    return report, raw


def summarize_rerounding(records, tol=2_500_000, name="round_16"):
    """Paired file-group bootstrap. Rotations and seeds repeat within each draw."""
    retained = [r for r in records if r["analysis"][name]["included"]]
    if not retained:
        return dict(defined=False, reason="no common intervals")
    names, sample = draws([r["group"] for r in retained])
    fits = sorted({(r["tag"], r["seed"]) for r in retained})
    counts = np.zeros((len(names), len(fits), 2, 3), dtype=np.int64)
    membership = {k:set() for k in fits}
    for r in retained:
        item = r["analysis"][name]["scores"][str(tol)]
        fit = r["tag"], r["seed"]
        key = (r["id"], r.get("interval", 0), r["group"])
        if key in membership[fit]:
            raise ValueError("repeated prediction")
        membership[fit].add(key)
        counts[names.index(r["group"]),fits.index(fit)] += [
            [item[model][k] for k in ("tp", "fp", "fn")] for model in ("fine","rounded")]
    if not all(v == membership[fits[0]] for v in membership.values()):
        raise ValueError("mixed target coverage")
    if not np.all(counts[...,0]+counts[...,1] == (counts[...,0]+counts[...,1])[..., :1]):
        raise ValueError("prediction count changed")
    weights = np.vstack((np.ones((1, len(names)), dtype=np.int32),sample))
    joint = (weights.astype(np.float64)@counts.reshape(len(names), -1)).reshape(-1,len(fits),2,3)
    tp, fp, fn = np.moveaxis(joint, -1, 0)
    f1 = ratio(2*tp, 2*tp+fp+fn).mean(1)
    delta = f1[:,0]-f1[:,1]
    if not np.isfinite(delta[0]):
        return dict(defined=False, reason="no reference or decisions")
    return dict(defined=True, fine=float(f1[0,0]), rounded=float(f1[0,1]),
                difference=float(delta[0]), interval=interval(delta[1:]), tolerance=tol, grid=name,
                groups=len(names), fits=len(fits), files=len(membership[fits[0]]))
