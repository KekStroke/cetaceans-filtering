# Learning to choose 300 hours of training audio

A label on a recording cannot identify every 2.5-second training example.
An unmarked interval can contain animal calls. Train a ranking function
with known positives (P) and unlabelled intervals (U). Evaluate it with
separate human labels after both selections have been sealed.

The two questions have different endpoints. Does the composition of the
audio change on recordings with annotations? Does changing the training
audio improve transfer of a fixed encoder? Either result can occur alone.

## Data roles

* Fit on the original training portion of [DORI-ONC](https://huggingface.co/datasets/DORI-SRKW/DORI-ONC)
  with the revision in `scale_source.REV`. Require the human provenance
  field, CC BY 4.0, training origin and source hashes. The collection is
  curated and annotations are preliminary. See also the provider's
  [positive-unlabelled study](https://arxiv.org/abs/2602.09295).
* Group by UTC date across stations. Hash the ASCII string
  `2027:YYYY-MM-DD` with SHA-256. Interpret the digest as a big-endian
  integer and use remainder zero modulo five for development. Exclude
  groups spanning dates and omit fitting dates within one day of any
  development date. Check parent, group, date, file hash and digital
  waveform separation. Require at least 200 P across 10 days for fitting,
  40 P across five days for development, and at least as many U in each.
  Stop before fitting if any check fails.
* Use human intervals for killer whale, humpback, Pacific white-sided
  dolphin, false killer whale, sperm whale, northern right whale dolphin,
  fin whale and minke. P requires a complete window inside one interval.
  Withhold other marked animal and uncertain signals from U, including
  five seconds on both sides. Omit U from recordings with unusable times.
  Manual noise marks alone do not establish a negative class.
* Score the existing 950-hour training pool after removing **all** original
  DORI recordings. Exclude DORI and Orcasound dates within one day of
  any original DORI date. Inherit the source and acoustic overlap checks
  of the scale experiment. Quarantine constant windows and repeated
  digital waveforms, including matches against reserved waveforms.
  Use the common 15-hour validation set only for SSL monitoring.
* Hold all labels on the added DORI dates away from model selection and
  sampling. Use [San Juan](https://doi.org/10.5281/zenodo.15390884) val
  and test only as reference clips. Never train or choose a threshold
  on those roles. Keep downstream evaluations separate from the ranking
  inputs. Record provider-level selection effects as a limitation.

## Ranking and matched sampling

Use mono 16 kHz blocks of 40,000 samples. Retain the first 240 frames of
the 128-bin teacher filterbank. Center once over the full plane and once
per frequency band over time. Scale each resulting channel by its RMS
with a floor of 0.01, clipping to ±6. Use two 3 × 3 convolution, group
normalization (8 groups) and GELU stages per block, then 2 × 2 max
pooling. Channel widths are 24, 48, 96 and 128. Average over frequency.
Compute a scalar logit for each time step. Average the mean logit with
the mean of the top three. Use logits only as an ordering.

Initialize from scratch with seed 17. Run 25 epochs of balanced P/U
binary cross-entropy with AdamW, batch 128, peak learning rate 0.001,
one warm-up epoch, cosine decay to zero, weight decay 0.01 and gradient
norm limit one. Shuffle positives once per epoch and fill the last batch
with replacement. For half the U examples prefer the same parent, falling
back to the station and then the global fitting set. Draw the rest from
all fitting U. Mask one time and one frequency band of up to 12 frames
and eight bins during training. Select the earliest epoch with maximal
development AP. Reload and verify its logits before scoring candidates.

Preserve the original source group within family and preparation. Use
family, station and UTC date within the extension. Allocate 432,000
windows proportionally by largest remainders with lexicographic ties.
For each stratum draw `uniform300` by a uniform permutation without
replacement (PCG64, 2027). For `ranked300` choose the highest scores
after a deterministic random tie break using a separate stream. Overlap
between arms is permitted. Within each arm a digital identity occurs at
most once. Retain position order by stratum and then window ID. Match
stratum counts exactly and write the selected indices, score vector,
identities, cutoffs, and `locked.json` **before** opening evaluation labels.
Fewer than 432,000 eligible windows, incomplete scores, nonfinite values
or a degenerate predictor stop the pipeline.

Use two fresh BEATs students with a shared frozen teacher. Follow the
online scale recipe for 20,000 updates of 80 examples, seed 17, 90 of
120 positions hidden, warm-up of 2,000 updates, peak rate 0.00002,
cosine decay and identical shuffled position and mask streams. Verify a
restore after 40 updates. Evaluate development at 10,000 and the final
tasks only at 20,000. Do both runs even if enrichment is weak.

## Decision rules

1. Measure the fraction of time intersecting the union of human
   cetacean intervals within the added DORI subset. Use half-open
   sample intervals. Compare with the realized uniform draw and its exact
   expectation (marked time times quota divided by group size, summed
   over groups, divided by selected time). Compare against within-stratum
   RMS and activity at the same quotas. Report days, parents, coverage,
   complete containment, individual taxa, non-orca and sea lion results.
   Group hydrophones from the same UTC date together. Resample 10,000
   paired sets of whole dates with replacement using PCG64 seed 2027.
   Recompute ratios of sums with the original selections held fixed.
   Require at least five positive dates and 95% defined draws. For both
   uniform references require a ratio of at least 1.25, lower paired
   95% percentile bound above zero for the difference and a positive
   difference in at least 80% of leave-one-day-out checks. To claim an
   advantage over both heuristics require both lower 97.5% bounds above
   zero. Report undefined ratios. Never extrapolate to unlabelled sites.
2. For the external clips report AP, AUROC, positive prevalence and
   positive share in the highest scoring third, rounded up in count.
   Use the central 2.5 seconds of each clip, the provider's negative class
   and both cetacean labels as positive. Reject digital matches and report
   exclusions. These are descriptive clip results with uncertain session
   structure and say little about alarms per hour in a stream.
3. Compare matched test predictions on Watkins accuracy (21 species,
   1,235 clips, 106 linked groups) and HICEAS AP (1,452 windows,
   eight dates). For each task use 10,000 paired resamples of whole
   groups and report 95% and Bonferroni 97.5% percentile intervals.
   Require at least 95% defined replicates on both tasks. Require a gain
   of at least one percentage point with a positive lower 97.5% bound
   and positive differences in at least 80% of leave-one-group-out
   checks on at least one task. Require the other lower 97.5% bound to
   exceed minus one point. Report local gains and harms even when the
   joint criterion fails. Other tasks remain secondary. One paired run
   cannot quantify variation between pretraining seeds.

## Running the modules

Use the environment, source bundles and role files in the
[execution guide](README.md). Use absolute paths and a new output
directory for each job. Replace shell variables with verified paths.
`$D` and `$R` below are the dataset and report roots under
`$MMB_Y/{datasets,reports}/marine-mammal-bench`. `$SHA_EXT` is the
digest of the final extension's `checked.json`. Freeze the protocol and
record its SHA-256 as `$PLAN` before building any labels.

```bash
python -m mmb.v4.filter_roles "$D/ssl300-random-v2/release" \
  "$D/legacy16/catalogs/DORI-ONC.jsonl" "$R/v4_dori" "$EXT" \
  "$R/v4_external" "$SAN_JUAN" "$ROLES" "$SHA_EXT"
```

Verify the receipt in `$MMB_OUT/ready.json`. Preserve the checksum
of `$ROLES/verified.json` as `$ID`. The GPU stage needs the same base
release, previous and updated extension packs, locally staged model
files, the role directory and the v3/v4 input bundles. Use a fresh
`$MMB_JOB` and `$MMB_OUT` on an A100 with sufficient host memory.

```bash
python -m mmb.v4.filter_train "$LOCAL" "$EXT" "$PRIOR" "$ROLES" "$ID" "$PLAN"
```

Preserve the selection directory `$DRAW=$D/$MMB_JOB`, the training
report `$TRAIN_REPORT`, and the selector subdirectory `$WEIGHTS` under
`$MMB_Y/models/marine-mammal-bench/runs/$MMB_JOB`. Verify
`$LOCK` against the SHA-256 of `locked.json` in the selection log.
Run the audit on CPU in another fresh output directory.

```bash
python -m mmb.v4.filter_audit "$ROLES" "$DRAW" "$TRAIN_REPORT" \
  "$WEIGHTS" "$PRIOR" "$EXT" "$R/v4_external/orcas.jsonl" "$INDEX" \
  "$ID" "$LOCK" "$PLAN"
```

The audit writes `assessment.json`, per-date statistics and two portable
ordered manifests in `$INDEX`. Keep the corresponding packs. Each
manifest is an address list. Use `filter_release.stream` with a Path to
the index, an arm name and a dictionary mapping `base` to the original
release root above its `release/` directory, `prior` to the old packs and
`extra` to the update. It yields position arrays and mono float32 audio
in storage order, verifies identities and leaves placement by position to
the caller. Follow the normal `probes`, `paired_ssl`, `students`,
`whistle_compare` and `secondary` routes for both arm names.

For new mono 16 kHz recordings, check the model digest in
`detector.json` and run the bounded scorer. Only complete windows are
scored. It writes metadata and logits without copying the audio.

```bash
python -m mmb.v4.filter_model "$WEIGHTS/detector.pt" "$MODEL_SHA" \
  "$SCORES" "$RECORDING" --device cpu --batch 16
```

Exact top-k selection requires a known quota plus access to the
recordings or storage for the retained examples. A universal probability
threshold cannot be inferred from this experiment.

To keep only the best positions for one new station-day, give its files
and a quota to the streaming command. For example, the following keeps
38 positions in descending score order in a new directory.

```bash
python -m mmb.v4.filter_stream "$WEIGHTS/detector.pt" "$MODEL_SHA" \
  38 "$DAY_OUTPUT" "$FIRST" "$SECOND" --device cpu --batch 16
```

This command retains a heap of 38 entries and a batch of waveforms.
Inputs must have distinct file names. Keep the original files and their
checksums. Seek to `first_frame` in `file` to retrieve each window
listed in `top.jsonl`. The quota must fit the available complete windows.
The tie key for new streams hashes the name and offset because the
final pool size can be unknown. The benchmark uses the saved PCG64
tie order instead. For an exact benchmark replay use the two locked
manifests, including all eligibility and digital identity checks.
