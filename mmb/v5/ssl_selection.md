# Extending a fixed SSL support

Use this module when the pretraining sampler has presented some windows more
than once. The support is the list of distinct training windows with at least
one presentation. Keep that list, then select enough new windows to reach the
target duration. Equal nominal duration requires equal window lengths.

Freeze source identities and splits before feature extraction. Assign a global
ID to each window and map recorder clocks to one sample rate in UTC. Resolve
duplicate recordings, equivalent PCM, padding, missing locations and embargoed
roles upstream. The functions below only check the indices, keys and times
supplied to them. Exclude all original windows during the extension, including
validation and unused portions. Exclude other held-out intervals as well.
Never use evaluation labels or test scores to choose a pretraining policy.

```python
import numpy as np
from mmb.v5.ssl_selection import exclude_overlaps, independent_intervals, extend_support

ticks = np.array([0, 10, 20, 20, 30, 30, 40, 50, 60], dtype=np.int64)
site = np.array(["sensor"] * len(ticks))
stratum = np.array(list("aaaaaabbb"))
scores = np.array([0., 0., 0., 2., 2., 2., 1., 4., 3.])
original = np.arange(3)
core = np.unique([0, 1, 1, 0])  # original window 2 was held out
pool = exclude_overlaps(np.arange(3, 9), original, site, ticks, 10)
pool = independent_intervals(pool, site, ticks, 10, seed=2027)
selected, allocation = extend_support(
    core, original, pool, stratum[pool], scores[pool], budget=5
)
assert selected[:2].tolist() == [0, 1]
assert len(selected) == 5 and set(selected).isdisjoint({2, 3})
```

Apply interval checks separately for each applicable timeline. Touching
boundaries are allowed. The common candidate list is thinned before ranking
by taking the earliest ending interval per location, using a seeded PCG64
permutation on sorted IDs to break equal starts. The fixed-width assumption
makes this a maximum-cardinality interval schedule. NumPy computes exact
integer ticks with explicit 64-bit bounds.

Within this common pool the largest-remainder rule apportions the required
number of additions by stratum size. Keys sort in ascending order for equal
remainders. Higher scores win within each stratum, with smaller IDs first for
ties. The support returns the sorted core followed by the sorted additions.
The same window may occur in separate experimental arms. Different historical
supports may prevent matching the final source mix or elapsed time. Report
both nominal and merged duration, between-arm overlap and presentation counts.

Run `python -m pytest tests/mmb/test_ssl_selection.py` from the project root.
