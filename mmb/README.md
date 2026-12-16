# MarineMammalBench v3

The [v4 extension](v4/README.md) adds recording-overlap diagnostics,
paired selection and scale experiments, further encoder adapters and
source-only click baselines. The v3 contract below remains fixed.

This directory contains the experiment code. It is independent of the repository's
filtering entry point. Start at the repository root and use `python -m mmb.<module>`.
The protocol is locked in [protocol.json](protocol.json). The base revision is
`a9683ef567c10e72e3dce3ca44959c74507ef6e7`.

| Question | Primary observation | Unit of uncertainty |
| --- | --- | --- |
| How well do frozen features distinguish Watkins species? | Out-of-fold classification accuracy | Original tape with linked recordings |
| Do click detections transfer in either direction? | One-to-one event matches at 20 ms | Target date for Watkins, target encounter or WAV for Dominica |
| Do calls transfer from a catalogue to recordings? | Time F1 and type macro-F1 from the same source head | Whole linked field day |
| Does the digitally available band matter? | Matched bandwidth contrasts and boing AP | Task-specific groups, always paired |
| What is the cost of moving timestamps? | Original F1 minus rounded F1 at 2.5 ms | Same detections and the same eligible groups |

No recordings, identifying manifests, private model artifacts, field summaries,
rankings, or trained weights accompany this source tree. The public code alone
cannot reproduce an owner-run experiment. See [inputs and access](INPUTS.md).
Use separate scratch and durable output directories, with absolute paths.

## Check the evaluation code

Use an isolated CPython 3.10 environment. This path works without CUDA, PyTorch,
a network connection after package installation, or any private data.

```bash
python -m pip install -r mmb/requirements-eval.txt
python -m pytest -q tests/mmb
python -m mmb.reproduce --help
```

To rebuild the internal full-file sensitivity analysis, an authorized operator
supplies the archive of predictions, role files and a local index. From a clean
checkout the single reconstruction command is

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m mmb.reproduce \
  "$REPORT_ROOT" "$LOCAL_INDEX" "$NEW_OUT" --workers 2 --scratch "$SCRATCH"
```

The index uses relative paths within `REPORT_ROOT`. Required keys are

| Key | Value |
| --- | --- |
| `scope` | `internal_full_file_sensitivity` |
| `roles`, `role_sha256` | Role directory and digest of its `roles.json` |
| `support` | Object with `path` and `sha256` for the owner-supplied contract |
| `species` | Parent of the per-model held-out predictions |
| `field_predictions` | Transfer root containing `transfer.json` |
| `clicks` | Object keyed by each locked encoder name. Each value has `fit` and `infer` directories |
| `expected` | Optional SHA-256 of the canonical result. Checked only after reconstruction |

The command verifies species decisions against class probabilities and folds,
recomputes both detector directions and field metrics, then builds paired
comparisons. `internal.json` is the product. `reconstructed.json` records
input digests, package versions and the output digest. Reusing a nonempty
output from another reconstruction is unsafe. Preserve both receipts.

## Reading the scores

* Eight encoders enter the frozen comparison. Perch is reported separately.
  Never select a model, layer, suppression radius or threshold using the target test.
* Each seed and source rotation produces one pooled target metric. Average the
  metrics, keeping every repeated fit on exactly the same target resample.
  A rotation never creates an extra independent target recording.
* Point annotations establish the reference events. They do not establish the
  absence of unmarked events in the rest of the recording. This edition leaves
  primary event F1, AP and the overall primary ranking null. Explicit
  `--full-file-sensitivity` enables the conditional calculation. Confirmed new
  coverage needs a versioned interval-aware scoring pass.
* The strict timing cohort uses the verified alignments. The complete transfer
  cohort includes the extra zero-shift recording only at 20 ms. The timing and
  full-cohort estimates are separate.
* Event matches are one-to-one with inclusive tolerance. Duplicate decisions can
  contribute false positives. Equal-score events enter AP together. Undefined
  ratios stay missing. A missing true class makes that macro score undefined.
  Resampling keeps undefined draws in the accounting without replacing them.
* For paired bandwidth differences use 10,000 group resamples with seed 2027.
  A lower bound strictly above −0.02 supports the lower rate, an upper bound
  strictly below −0.02 exceeds the loss margin. Equality is inconclusive.
  Insufficient class or group support prevents a decision. Intervals condition
  on the trained weights. Unverified acquisition chains limit interpretation
  to digital filtering of the supplied signal.

[Execution guide](RUNNING.md) covers the training, independent scoring, timing,
corpus release and continuation interfaces. All commands that process owner
data, including the generation of reports, run in the approved environment.
