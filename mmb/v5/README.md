# Reusing the frozen audio probe

This package takes a fixed manifest and a matrix of features. It does not create
new splits or download data. Use the existing project evaluation environment
with Python 3.10.14, NumPy 1.23.5, SciPy 1.10.1 and scikit-learn 1.2.2.
Pin the libraries and set BLAS
threads to one for a strict replay. A future scikit-learn version that removes
the explicit multinomial option requires a revalidation.

## Data contract

Bring an authorized UTF-8 CSV. The required fields are
`protocol,item_id,label,group_id,joint_id,outer,inner0,inner1,inner2,inner3,inner4`.
Supply each ID once per route. C5 holds out groups of equivalent clips, T5
holds out recordings with linked copies, J5 uses the joint grouping for both
splitting and uncertainty. Keep the same joint IDs on every route. Each group
must stay together throughout outer and inner splits. For outer test fold
`k` in 0..4 the value of `inner{k}` is -1 on that test and 0..2 elsewhere.
IDs, labels and group assignments must already be frozen. Validation of the
CSV cannot establish whether the caller linked all acoustic copies.

An encoder should see only the authorized waveform and predeclared transforms.
Return one fixed-length vector per requested depth, with identical aggregation
for all samples. Preserve the window, padding and channel policy in the input
manifest. Fit no normalization on the evaluation set. Record the model revision,
all weight hashes and possible downstream exposure separately.

```python
from pathlib import Path
import numpy as np
from mmb.v5.adapter import export
from mmb.v5.evaluation import checksum

# records contains (item_id, waveform), in the order in inputs.csv.
# encode is your frozen forward pass, returning [n_depths, n_channels].
layers = [3, 6, 9, 12]
export(
    Path("new.npz"), [i for i, _ in records], layers,
    np.stack([encode(waveform, layers) for _, waveform in records]),
    weights_sha256=checksum(Path("weights.bin")),
    inputs_sha256=checksum(Path("inputs.csv")),
)
```

The IDs must match the full cohort. The adapter joins by key and hashes
dtype, dimensions and C-order bytes. The two declared digests describe
provenance but cannot verify the upstream pipeline.

## From features to predictions

```sh
python -m mmb.v5.adapter folds.csv new.npz run1 --model example
python -m mmb.v5.evaluation folds.csv run1/predictions.csv --models example
python -m mmb.v5.adapter folds.csv new.npz run2 --model example --fixed-layer 6 --fixed-c 0.1
python -m mmb.v5.evaluation folds.csv run2/predictions.csv --mode fixed --models example
python -m pytest tests/mmb
```

Use a fresh output directory. Check the final completion receipt. Each fold
contains a committed selection, outer coefficients and posterior probabilities.
The nested mode saves each inner fit and out-of-fold response. Standardization
and balanced logistic regression train anew on each split. Maximize the pooled
number correct where the true class occurred in the corresponding training
split. A tie favors smaller C, then deeper layers. The grid is 0.01, 0.1, 1, 10.
All external examples must have training support. The public adapter reads
labels to validate the fold design and supplies only training labels to each
fit. It is not an infrastructure boundary against deliberate access.

To compare several models, combine prediction rows under one header and pass
all their IDs after `--models`. The requested panel must be complete, including
J5. The score is the median of within-model C5 minus T5 differences in
percentage points. The interval resamples whole joint groups 10,000 times
with the same draw for all models. It is conditional on these fitted heads
and this panel. A single-model gap is descriptive. A changed cohort, panel,
window or split must receive its own identifier. Never combine models with
different access conditions into a public aggregate.

For bugs, open a repository issue with a minimal synthetic input and dependency
versions. Keep private recordings, identifiers, manifests, weights, results and
cluster logs out of issues, commits and pull requests.
