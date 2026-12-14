"""Integer-nanosecond scoring within continuous annotation intervals."""
import numpy as np


def peaks(t, score, radius):
    """Indices of the surviving leftmost plateau maxima in time order."""
    t, score = np.asarray(t), np.asarray(score)
    if t.ndim != 1 or score.shape != t.shape or radius < 0 or not np.isfinite(score).all():
        raise ValueError("invalid peak inputs")
    if not len(t):
        return np.empty(0, np.int64)
    if (np.diff(t) <= 0).any():
        raise ValueError("time grid must increase")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(score) != 0)]
    v = score[starts]
    cand = starts[np.r_[True, v[1:] > v[:-1]] & np.r_[v[:-1] > v[1:], True]]
    if radius == 0 or len(cand) < 2:
        return cand
    order = np.argsort(-score[cand], kind="stable")
    times = t[cand]
    lo, hi = np.searchsorted(times, times - radius), np.searchsorted(times, times + radius, "right")
    blocked = np.zeros(len(cand), bool)
    keep = np.zeros_like(blocked)
    for j in order:
        if not blocked[j]:
            keep[j] = True
            blocked[lo[j]:hi[j]] = True
    return cand[keep]


def match(pred, ref, tol):
    """Maximum cardinality, inclusive tolerance. Repeated TOAs remain distinct."""
    a, b = np.sort(pred), np.sort(ref)
    i = j = tp = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tol:
            i += 1
        elif b[j] < a[i] - tol:
            j += 1
        else:
            i += 1
            j += 1
            tp += 1
    return tp, len(a) - tp, len(b) - tp



H = 1_250_000
TOLERANCES = (500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 20_000_000)


def radius(sequences):
    """Do not form a gap across annotated intervals or files."""
    parts = [np.diff(np.sort(np.asarray(seq, dtype=np.int64))) for seq in sequences if len(seq) >= 2]
    n = sum(map(len, parts))
    if n < 100:
        return 0
    i = (n+99)//100-1
    q = int(np.partition(np.concatenate(parts), i)[i])
    return H * min(8, max(0, (q+H-1)//H-1))


def reachable(query, sites, tolerance):
    if not len(sites):
        return np.zeros(len(query), bool)
    return np.searchsorted(sites, query+tolerance, "right") > np.searchsorted(sites, query-tolerance)


def ceilings(grid, ref, tol, r):
    """Independent reach, one-to-one matching and separated local maxima."""
    grid, ref = np.asarray(grid, dtype=np.int64), np.sort(np.asarray(ref, dtype=np.int64))
    if np.any(np.diff(grid) <= 0) or min(tol, r) < 0:
        raise ValueError("invalid grid")
    possibles = np.searchsorted(grid, ref-tol)
    stops = np.searchsorted(grid, ref+tol, "right")
    absolute = int(np.sum(stops > possibles))
    any_match = separated = 0
    a = b = 0
    for lo, hi in zip(possibles.tolist(), stops.tolist()):
        a, b = max(a, lo), max(b, lo)
        if a < hi:
            any_match += 1
            a += 1
        if b < hi:
            separated += 1
            b = max(b+2, int(grid.searchsorted(grid[b]+r, side="right")))
    return absolute, any_match, separated, len(ref)


def match_detail(pred, ref, tol):
    """Return TP, FP, FN and extra predictions near a matched annotation."""
    p, r = np.sort(np.asarray(pred, dtype=np.int64)), np.sort(np.asarray(ref, dtype=np.int64))
    use, matched = np.zeros(len(p), bool), np.zeros(len(r), bool)
    i = 0
    for j, (first, stop) in enumerate(zip(np.searchsorted(p, r-tol), np.searchsorted(p, r+tol, "right"))):
        i = max(i, first)
        if i < stop:
            use[i] = matched[j] = True
            i += 1
    dup = int(reachable(p[~use], r[matched], tol).sum())
    tp = int(matched.sum())
    return np.array([tp, len(p)-tp, len(r)-tp, dup], dtype=np.int64)


def tp_increments(time, score, ref, tol):
    """Change in maximum matching cardinality for each ranked candidate.

    Adding one candidate can raise TP by at most one. Search for an augmenting
    path only within that file. This is equivalent to rerunning the ordered
    greedy matcher at every prefix. The identity of individual matches for
    duplicate counts is separately computed by match_detail at the threshold.
    """
    ref = np.sort(np.asarray(ref, np.int64))
    time = np.asarray(time, np.int64)
    if len(time) != len(score) or not np.isfinite(score).all():
        raise ValueError("invalid candidate vector")
    increases = np.zeros(len(time), dtype=np.int8)
    if not len(time) or not len(ref):
        return increases
    lo = np.searchsorted(ref, time-tol)
    hi = np.searchsorted(ref, time+tol, "right")
    possible = np.flatnonzero(lo < hi)
    occupant = [-1] * len(ref)
    lo, hi = lo.tolist(), hi.tolist()
    for i in possible[np.argsort(-np.asarray(score)[possible], kind="stable")].tolist():
        if hi[i]-lo[i] == 1 and occupant[lo[i]] >= 0:
            other = occupant[lo[i]]
            if hi[other]-lo[other] == 1:
                continue
        work, visited = [i], {}
        free = -1
        for candidate in work:
            for slot in range(lo[candidate], hi[candidate]):
                if slot in visited:
                    continue
                visited[slot] = candidate
                prev = occupant[slot]
                if prev == -1:
                    free = slot
                    break
                work.append(prev)
            if free != -1:
                break
        if free == -1:
            continue
        increases[i] = 1
        # Each non-root candidate has exactly one previously occupied slot.
        parents = {occupant[k]: k for k in visited if occupant[k] != -1}
        while True:
            who = visited[free]
            occupant[free] = who
            if who == i:
                break
            free = parents[who]
    return increases


def pr_curve(examples, tol=20_000_000):
    """Each example contains sorted times, candidate logits and annotation times."""
    scores, increments, positives = [], [], 0
    for t, s, ref in examples:
        positives += len(ref)
        scores.append(np.asarray(s, np.float64))
        increments.append(tp_increments(t, s, ref, tol))
    if not scores or not sum(map(len, scores)):
        return np.array([]), np.array([], int), np.array([], int), positives
    s = np.concatenate(scores)
    order = np.argsort(-s, kind="stable")
    values = s[order]
    end = np.r_[values[:-1] != values[1:], True]
    tp = np.cumsum(np.concatenate(increments)[order], dtype=np.int64)
    return values[end], tp[end], np.flatnonzero(end)+1, positives


def event_ap(examples, tol=20_000_000):
    _, tp, count, positives = pr_curve(examples, tol)
    if not positives:
        return None
    return float(np.sum(np.diff(tp, prepend=0) * (tp / count)) / positives)


def logit_threshold(code):
    if not 1 <= code < 100:
        raise ValueError("invalid probability code")
    return float(np.log(code/(100.-code)))


def calibrate(examples):
    values, tp, count, positives = pr_curve(examples)
    result = {"f1": None, "p50": None, "p80": None}
    if not positives:
        return result
    options = []
    for code in range(1, 100):
        k = np.searchsorted(-values, -logit_threshold(code), side="right") - 1
        if k < 0:
            continue
        hits, total = int(tp[k]), int(count[k])
        options.append(dict(threshold=code, tp=hits, fp=total-hits, fn=positives-hits,
                            precision=hits/total, recall=hits/positives, f1=2*hits/(total+positives)))
    for key, minimum in (("f1", 0), ("p50", .5), ("p80", .8)):
        usable = [v for v in options if v["precision"] >= minimum]
        result[key] = max(usable, default=None, key=lambda v: (
            v["f1"] if key == "f1" else v["recall"], v["precision"], v["threshold"]))
    return result
