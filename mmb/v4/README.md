# MarineMammalBench v4

The [study design](DESIGN.md) specifies what can be compared and why.
The [selector guide](SELECTOR.md) covers training, evaluating and applying
the acoustic filter and replaying two equal 300-hour draws.
The [v3 execution guide](../RUNNING.md) covers the underlying frozen
assets, roles, training and scoring contracts. This extension adds
source-held-out detectors, selection and size controls for self-supervision,
and tests across species, recording collections and whistle tasks. All
commands below run from the repository root with absolute paths.

## Reproduce a public-data comparison on CPU

The whistle controls need no private recordings, model weights, PyTorch,
cloud account or Watkins data. Use Linux, CPython 3.10, the pinned numerical
stack, a writable scratch directory and an empty working directory. Allow
about 32 GiB of free space on that filesystem, including the 20 GiB reserve
enforced by the storage checks. Ingest checks for 24 GiB and packing checks
for 25 GiB after ingest. The two [locked public datasets](openwhistle.json)
download in shards, with compressed source files totalling about 4.9 GB.
Keep their CC BY 4.0 attribution and check the source pages before use.

```bash
set -euo pipefail
python -m pip install -r mmb/requirements-eval.txt pyarrow==14.0.2
python -m pytest -q tests/mmb
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MMB_CPU=2
export MMB_Y="$(mktemp -d)"
export TMPDIR="$MMB_Y/scratch"
mkdir "$TMPDIR"
datasets="$MMB_Y/datasets/marine-mammal-bench"
mkdir -p "$datasets" "$MMB_Y/ingest" "$MMB_Y/views" "$MMB_Y/control"
MMB_OUT="$MMB_Y/ingest" MMB_JOB=whistles python -m mmb.v4.whistles
MMB_OUT="$MMB_Y/views" MMB_JOB=view python -m mmb.v4.whistle_pack "$datasets/whistles"
MMB_OUT="$MMB_Y/control" python -m mmb.v4.whistle_score \
    "$datasets/whistles" "$datasets/view" --controls
echo "$MMB_Y/control/whistle_summary.json"
```

The first command after setup verifies file digests and checks roles,
sessions and PCM. Expect 16,954 task rows and 13,954 distinct waveforms.
The pack contains two digital views. A second, optional positional argument
to `whistle_pack` points to v3 species roles to include a separate
native-rate Watkins comparison. The spectral probe covers all three tasks. Duration applies to
classification only, since the presence windows all last 0.5 seconds.
RMS and activity apply to presence only. Expect seven prediction files. The
validation role chooses the threshold, layer and regularization. Check
`whistle_verified.json` and keep the per-task `lock.json`, decisions and
scores together. Reuse the verified data across models.

## What the larger experiment requires

The full matrix requires the [v3 inputs and access](../INPUTS.md).
Neither the private role index nor the source recordings, model files,
derived predictions or results are distributed. Use only independently
authorized material and approved compute locations. Run model inference
with inputs and source roles, then run evaluation separately with the
held-out labels. Use a new empty output directory per job. Keep file
digests and software versions together with the receipts. An exploratory
full-file calculation always records its annotation assumption.

* `MMB_Y` is a **local absolute root**. Set `MMB_OUT` to the report directory
  for the current stage, `MMB_JOB` to its unique run key, `MMB_CPU` to the
  worker limit and `TMPDIR` to worker-local scratch. Put input collections
  in `datasets/marine-mammal-bench`, report bundles in
  `reports/marine-mammal-bench` and run checkpoints in
  `models/marine-mammal-bench/runs` below that root.
* Use the [v3 neural environments](../RUNNING.md#environment) for the
  PyTorch and fairseq stages. The single-vector backends use isolated
  environments with TensorFlow 2.20.0 for Google models or ONNX Runtime
  1.19.2 for BirdNET+. Keep inference and the pinned scikit-learn scorer
  in separate processes. Limit numerical libraries before import. Record
  actual PyTorch threads when running on CPU.
* [sources.json](sources.json) records upstream asset references including
  repository revisions, sizes and digest pins where available.
  `python -m mmb.v4.retrieve` requests the full external list. Review the
  terms and available space first. It can record a partially successful
  inventory. Verify **each required** `ok`, length and hash in
  `receipts.json` before proceeding. The adapter expects the model
  subdirectories and this receipt in the weights directory.
  The BirdAVES URLs do not pin a revision. Check the two downloads
  against these SHA-256 values before using them.

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | `birdaves-biox-base.torchaudio.pt` | 377566237 | `3427869cb939e48fa3052db0f2e611705b83f42e8f9feab65280d9d3f195d72a` |
  | `birdaves-biox-base.torchaudio.model_config.json` | 999 | `5c6ad4a9469bfa0f4ca705eed0cb814241048546833cbd291a32a6082ed96dc9` |


  [echo_tables.json](echo_tables.json) pins the separately retrieved
  coefficient inputs to the specialist control. No upstream implementation
  or tables are bundled. Follow the linked upstream terms.

## Data layout and execution order

The directory names below are logical input names under the report root.
They need no managed storage service. Materialize equivalent artifacts
under these names or map them in a private staging area. In particular,
a path in a source manifest still needs to resolve to the verified bytes.
Do not edit a signed manifest in place.

| Input bundle | Required contents |
| --- | --- |
| `v3_roles` | Roles, grouped species folds and sealed evaluation inputs from v3. Scoring side only for target labels |
| `v3_audio`, `v3_route`, `v3_strict` | Audio view, parent-level roles and verified prompt inputs |
| `v4_route`, `v4_strict` | Corresponding inference-safe views, with hashes bound to the same audio and identities |
| `v3_controls` | Matched masters, species and HICEAS inputs for the v3 controls |
| `v3_energy` | Sealed energy outputs at 8, 16 and 32 kHz |
| `v3_uniform/T16000` | Original training trace, slot IDs, 10k and 20k checks, features and state |
| `v3_fingerprints` | Parent fingerprint bank used for scale screening |
| `v3_perch`, `v3_perch_gpu`, `v3_perch_eval` | Independently obtained Perch model and matched v3 species artifacts |
| `v4_catalog`, `v4_external`, `v4_selection` | Retrieval receipts, external inventories and selection diagnostics |
| `v4_activity`, `v4_dori`, `v4_exposure` | Slot maps, independent training-interval matches and exposure ledgers |
| `v4_boundary`, `v4_score5`, `v4_score11`, `v4_score23` | Boundary design and predictions, then source-specific calibrated scores by seed |
| `v4_echo_tables`, `v4_echo` | Verified third-party coefficients and sealed series outputs |

### Frozen benchmarks

1. Lock inputs as in v3. Use `mmb.v4.reference` for sequence encoders.
   Its two positional paths are the v3 model bundle and the new weights
   directory. Set `MMB_AUDIO` to an inference-safe input directory.
   Check `verified.json` for each task/model. With a previously verified
   fit, use `--stages clicks --reuse-clicks "$PREVIOUS_REPORT"` to rerun
   only inference. Keep that run's checkpoint directory accessible.
2. Use `mmb.species` in each grouping. For single-vector models use
   `clip_pack pack`, `clip_infer` and `clip_pack heads` with matching
   scratch, model and sample rate. `perch_reference` is a supplementary
   clip-split path. The 44.1 kHz view of OpenWhistle has a separate ID.
   Run `site` only in the approved environment.
   If L-BFGS exhausted its budget in a logged species run, audit the
   sensitivity separately. The two primary score directories must include
   per-fold searches, iterations, predictions and fitted heads.

   ```bash
   python -m mmb.v4.solver_check "$FEATURES" "$ROLES" "$SCORES" \
     "$SENSITIVITY" "$NAME" --workers 2
   ```

   Supply the same feature root, roles and model key used by `mmb.species`.
   Keep `$SENSITIVITY` outside the primary result tree. The check uses the
   original candidate grid and reruns only capped inner fits, then capped
   or reselected final heads.
3. Score sealed click predictions with `mmb.click_metrics` and the explicit
   `--full-file-sensitivity` flag. Use `mmb.timing` for the within-cell
   comparison and `mmb.timing_tables --reference-v4` to admit the extra
   systems for the descriptive table. Keep native and common grids distinct.
4. With the whistle data from the public example, `whistle_encode` accepts
   the worker model root, waveform view and SHA-256 of `pack.json`.
   Use `whistle_clip` for clip backends. Pass each model's feature directory
   after the view in `whistle_score`. Then run `whistle_compare` on one
   or more disjoint sets of scored models. It checks the cohort, role digest,
   locks, decisions and confusion matrices before recomputing contrasts.

### Replaying detector operating curves

Run `python -m mmb.v4.alarm_curves INPUTS ROLES OUT --root ROOT --workers 2`
after `click_metrics` scoring. INPUTS is a JSON object keyed by encoder
name. Each entry has `fit`, `pred` and `score` directories, absolute or
relative to ROOT. These contain the original source selection, inference
receipt and raw logits, and the matching scoring receipt. ROLES contains
the verified click manifest. OUT should be empty. The replay reuses
source-selected depths and suppression radii. It verifies the original
true positives, false positives, missed events and background alarm count
for every run. The continuous recordings stay in their original roles.
Do not sum background hours across repeats or select a new threshold
using target recall or alarm rates. The grid is descriptive.

### Simple click detectors

Run `python -m mmb.v4.boundary --seeds 5 11 23 --control` in a fresh
training directory. The training command also creates a random control for
seed 5. Use `--control-only --seeds 11 23` in another directory to generate
the other two initializations. For each seed run `boundary_score` on its
prediction root with the corresponding `--seeds` and random-control
option. Keep the signed design and a separate output for each set.
`threshold` diagnoses discrete versus exact source calibration.
`boundary_report` reads the original runs, with `--paired-controls` for
supplemental random seeds. Ensure the seed assignments in the source
bundles match that design.

Store the primary scores under `v4_score5`, `v4_score11` and `v4_score23`
in the reports root. A threshold pass reads the seed 5 scores from
`v4_score5` and the other neural scores from the active output directory.
Use the following layout so the summary reader can find every threshold.
`EXTRA` is the directory with the two supplemental random-control scores.

```bash
R="$MMB_Y/reports/marine-mammal-bench"
MMB_OUT="$R/v4_score11" python -m mmb.v4.threshold 8000 16000 32000 nce-5 nce-11 random-5
MMB_OUT="$R/v4_score23" python -m mmb.v4.threshold nce-23
MMB_OUT="$EXTRA" python -m mmb.v4.threshold random-11 random-23
mkdir -p "$R/boundary_summary"
MMB_OUT="$R/boundary_summary" python -m mmb.v4.boundary_report --paired-controls "$EXTRA"
```

Run `echo_tables` separately, then `echo` with the verified master, route
and parameter roots. `echo_score` consumes sealed output events. Use
`echo_response` to compare the digital filters and `teager` to evaluate
the source-calibrated candidate score. Keep the full and first-stage
detectors, filter sensitivities, and calibrated candidates in separate rows.

### Training controls

1. Build the v3 `ssl300-random-v2` release first. `activity` writes the
   initial window scores and mappings. `balance` takes the initial report
   key and checks slots against the uniform trace. Retain the matching
   `stats.npz` and the final `sample.npz`, `energy.npz` and
   `verified.json` together under `v4_activity`. Use `dori`, `exposure`,
   `positives` and `indicator` for the independent checks. Never use
   their outputs to select audio.
2. For B use the v3 indexed runner with `MMB_TRAIN_SAMPLE` set to
   the absolute activity map and `MMB_INDEX_SHA` to the expected digest
   of the original window index (`windows_sha` in the map receipt).
   Leave the selection environment unset for A. Preserve masks, rank
   assignment and the order of **slots**. Track the identity of the
   training **audio** independently.
3. For C, `python -m mmb.v4.distill "$LOCAL" --arms A17 B17 RMS17` runs
   the teacher baseline and three matched adaptation arms. The second
   seed belongs to a separate, deferred replication. The `--arms` option
   also accepts a subset for recovery. When an arm has a checkpoint,
   verify its contract, training state, next update and optimizer schedule.
4. D requires a separately qualified 16 kHz archive under
   `datasets/marine-mammal-bench/legacy16` including preparation receipts,
   `catalogs`, `prepared` and `index/split.json`. The scripts do not infer
   rights or provenance from filenames. Use `scale_source`, `scale_check`,
   `scale_extend` and `assemble` to screen and construct the logical packs.
   `scale_train` takes model root, extension and expected receipt hash.
   For a logical release, pass its updated directory and use
   `--prior PREVIOUS_RELEASE`. Both release manifests, every reused interval
   and the concatenated byte digests are checked before streaming physical
   members at the verified offsets. This avoids a second pack on scratch.
   Keep the fixed validation set and both population indexes.
5. Run `probes` on frozen features alone, pinning the corresponding
   checkpoint digest. Use `paired_ssl` for the two primary endpoints.
   `students` runs the final secondary transfers. For these selected-layer
   click outputs use `mmb.click_metrics --selected-only` together with the
   explicit annotation assumption. `secondary` checks original and adapted
   systems against consistent targets and checkpoint receipts.

### Input validation and scale decision

* Run `python -m mmb.v4.baleen PROVIDER_ZIP` with a local copy obtained from
  [Dryad](https://doi.org/10.5061/dryad.x0k6djj2d) after signing in. Use
  version 469775. The loader checks the two nested ZIPs separately against
  the provider SHA-256 values. Child archives are streamed to scratch
  within explicit limits. Model bundles remain unopened. Set a fresh
  MMB_OUT and run `python -m mmb.v4.baleen_index INVENTORY` on the first
  stage's output. It binds offsets to individual audio files, logs
  unresolved selections, preserves source labels, flags overlapping
  source days and writes only eligible training rows to
  `train_candidates.jsonl`. Frame ends are exclusive. Check the observed
  counts against the documentation before using them. A name-based
  clock comparison cannot rule out edited or time-shifted copies.
* `amplitude` is an optional post hoc sensitivity check on an unchanged
  frozen whale indicator. Run `prepare` with the six source paths shown
  by `--help`, then `infer` in the TensorFlow environment and `summary`
  in the reporting environment, all with the same empty output and scratch
  directories at startup. `master` points to the original 300 h master,
  `clips` to the source ZIP. The other four paths point to the indicator,
  exposure, activity and external-data inventories. The diagnostic checks
  unmodified predictions before applying one fixed gain rule. It never
  selects training clips. Unlabelled windows have unknown status.
* `coverage ACTIVITY EXPOSURE INDICATOR OUT` reads the original input
  scores, human training intervals and fixed seed-17 slot order. These
  arguments are directories. ACTIVITY contains stats and both sampling
  maps, EXPOSURE contains `marks.npz`, `order.npz` and their summaries,
  and INDICATOR contains the frozen whale model's full score array and
  receipts. Use a fresh OUT for `coverage.json`. Treat the retention curve,
  one-pass counts and fixed-schedule effects as separate estimands.
* `more_marks RELEASE SHA256 DORI_AUDIT PREVIOUS_INDEX` reads the exact
  decoded frame counts and segment receipts for the additional human
  examples. `mbari_probe DAYS_JSON SHA256` lists the public 16 kHz catalog
  and verifies four short ranges. It does not create a training set.
* Run `scale_decision FEATURES ROLES CONTROLS` after both U10000 and U20000
  transfers. Keep both arm directories under FEATURES as `small` and
  `full`. Its decision only depends on the development folds and dates.
  Use `student_probes ARM AUDIO VIEW DIGEST CHECKPOINT PACK_HASH` for the
  two additional frozen animal2vec comparisons. Use separate output
  directories for A and B. Set `primary_complete` to true in the
  `secondary` input if the replication is deferred. Each of A and B
  requires `common` pointing to its student probe directory, plus
  `species` and `whistle` pointing to the corresponding probe scores.
  For each adapted BEATs arm, set `common` to the verified transfer
  directory, `probe` to the arm's U20000 parent, `whistle` and `species`
  to the two probe score roots and `field` to the scored directory.
  The click entry is a pair of `fit` and `score` roots. Hash receipts
  tie each transfer to the fixed encoder across all downstream tasks.
* Invoke each module with `python -m mmb.v4.MODULE`. For clip-only controls,
  `whistle_clip prepare VIEW BACKEND_RATE 16000` uses the limited input.
  Replace 16000 with 44100 for the wider input. Run the encoder on the
  same scratch volume, preserving the inputs and output names. Pass
  `--clip-views FILE` to `whistle_compare` for an 18-system panel. The
  JSON object maps each of `bird`, `gmwm` and `perch_v2_2` to two paths,
  `common` and `wide`. Each path points to a directory with the matching
  feature receipt. The common input keeps the canonical model name in the
  summary. Wider inputs are suffixed `_wide`.

## Reading the evidence

`ranking` consumes a private index containing `scope` set to
`internal_full_file_sensitivity`, the `roles` directory and three objects
keyed by encoder. Entries in `species` contain `linked` and `pcm_f32`
prediction roots. Entries in `clicks` have `fit`, `score` and `timing`.
`field` maps model keys to scored directories. An optional `native` species
entry is reported separately. Keep the verification file next to the
ranking. `recording` evaluates the corresponding split controls.

`choice` accepts the ranking directory and the result of `whistle_compare`.
It uses a fixed list of open-task columns. It reports the observed score
gap from using one task's best encoder on another task and chooses uniformly
among tied winners. The maximum is taken on the target sample itself.
This exploratory comparison will generally be optimistic about how much
selection could improve. It creates no new model, tuning decision, omnibus
leaderboard or permission to publish.

A successful exit alone is insufficient. Inspect coverage, prediction and
input digests, all expected arms, the number of independent groups, class
support, the number of undefined resamples and the recorded failure list.
Do not turn missing runs into zeros.
