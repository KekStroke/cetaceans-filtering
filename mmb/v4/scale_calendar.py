"""Choose extension validation days by physical availability and fixed hash ties."""

from __future__ import annotations

from collections import Counter
from datetime import date
from functools import lru_cache

from .scale_source import CAP, days, order

HOUR = 720


def capacity(records):
    group = Counter()
    eligible = {}
    for r in records:
        d = date.fromisoformat(r["day"])
        group[d, r["station"]] += len(r["slots"])
        if eligible.setdefault(d, r["validation_ok"]) != r["validation_ok"]:
            raise ValueError("inconsistent day status")
    support = Counter()
    for (d, _), n in group.items():
        support[d] += min(CAP, n)
    return support, eligible


def assignment(records, hours):
    """Minimize unavailable adjacent time by choosing contiguous or isolated days.

    The score uses capacities only. SHA order is the last tie breaker.
    No downstream outcome, raw acoustic score or annotation enters this rule.
    """
    available, eligible = capacity(records)
    validation = hours * HOUR // 20
    train = hours * HOUR - validation
    held, excluded = set(), set()
    remain = validation
    while remain > 0:
        choices = []
        for d, n in available.items():
            if d in held or not eligible[d] or not n:
                continue
            lost = sum(available[t] for t in days(d) if t not in excluded)
            net = lost - min(n, remain)
            choices.append((net / min(n, remain), net, -min(n, remain), order(d.isoformat()), d))
        if not choices:
            return None
        d = min(choices)[-1]
        held.add(d)
        excluded.update(days(d))
        remain -= available[d]
    extra = sum(n for d, n in available.items() if d not in excluded) - train
    if extra < 0:
        return None
    return dict(
        held=sorted(t.isoformat() for t in held),
        excluded=sorted(t.isoformat() for t in excluded),
        spare=extra,
        train=train,
        validation=validation,
    )


def schedule(items):
    families = ("dori_onc", "pacific_sound")
    pools = [[r for r in items if r["family"] == family and r["slots"]] for family in families]
    upper = [sum(capacity(pool)[0].values()) // HOUR for pool in pools]

    @lru_cache(None)
    def solve(j, hours):
        return assignment(pools[j], hours)

    for target in range(700, 600, -20):
        target_onc = round(550 * target / 700)
        splits = range(max(0, target - upper[1]), min(target, upper[0]) + 1)
        for n in sorted(splits, key=lambda h: (abs(h - target_onc), -h)):
            allocation = [solve(0, n), solve(1, target - n)]
            if all(allocation):
                return dict(hours=target, capacity=upper, schedule=dict(zip(families, allocation)))
    return dict(hours=600, capacity=upper)
