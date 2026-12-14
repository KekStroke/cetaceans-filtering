# Running the experiment

Use Linux paths and fresh, separate directories. `python -m mmb.<module> --help`
describes concrete arguments. Examples below assume shell variables pointing to
the indicated files or directories. Large downloads, signal conversion, training
and reconstruction need appropriately sized batch workers.

## Environment

* The small [evaluation environment](requirements-eval.txt) supports the tests
  and offline reconstruction. Keep the numerical stack fixed across scorers.
* Neural runs use Python 3.10, torch and torchaudio 2.2.2 with CUDA 12.1.
  The adapter overlay uses transformers 4.46.3, huggingface-hub 0.26.5,
  tokenizers 0.20.3, safetensors 0.4.5, timm 0.6.12 and einops 0.8.0.
  Use the audited vendor code and weight revisions. Isolate the reference
  encoder environment where required.
* The indexed SSL worker uses fairseq revision
  `920a548ca770fb1a951f7f4289b4d3a0c1bc226f`, Hydra 1.0.7,
  OmegaConf 2.0.6, PyTorch 2.2.2, Triton, NumPy 1.23.5 and SciPy 1.10.1.
  [SSL overlay](ssl-overlay.txt) records package versions layered over the
  worker image. Use it together with the worker image.
  Keep the image identity, wheel hashes, GPU and driver versions in run receipts.
* Set OMP, MKL and OpenBLAS thread counts before importing numerical libraries.
  For multiprocess scoring use one thread per child. Verify actual thread counts
  when changing the inference worker. Keep only one entry point per machine
  when an application owns its distributed launcher.

## Supervised roles and the frozen roster

1. Prepare verified input tables with `mmb.prepare` and run `mmb.quality`,
   `mmb.splits` and the leakage checks. Inspect roles and class support.
   Save the split hashes before supervised work. Keep the original linked
   splits for the primary species comparison and the clip split diagnostic.
2. Package streams with `mmb.pack`, create routing with `mmb.routing`, and
   build the approved field prompts using `mmb.strict`. Separate the private
   key and target annotation tables from model inputs.
3. Resolve and verify weights with `mmb.weights` and `mmb.assets`. Stage model
   assets to scratch, probe adapters, and record clock geometry and representation
   depths. `mmb.features` exposes the approved intermediate layers. Run the
   synthetic two-event and timing controls before the detector fits.
4. `mmb.species` selects the layer and regularization in nested training folds.
   `mmb.detect` fits the heads, chooses on source development, and locks
   source calibration. `mmb.infer` writes blind target predictions including
   the background-only recordings. Retain the original logits and the head
   selection receipts. `mmb.field` implements the source transfer and
   `mmb.adaptation` the field-development comparisons.
5. Score on a separate CPU worker with the original roles. Preserve checksums,
   the lists of IDs, head seeds, source rotation and group contributions.

```bash
python -m mmb.click_metrics "$ROLES" "$FITTING" "$PRED" "$SCORES" --full-file-sensitivity
python -m mmb.field_metrics "$ROLES" "$TRANSFER" "$PRIVATE_SCORES" --mode A
```

Use `mmb.timing` and `mmb.timing_tables` for native cells and paired precision
diagnostics. The donor controls in `mmb.context` require comparable background
from the same recording with a verified event-free interval. A failed
prerequisite leaves that analysis unavailable. Never silently substitute a
different recording or an unreviewed candidate interval.

## Build the self-supervised corpus

The private review bundle supplies the 56-row source plan. Its SHA-256 is
`3c678334e44c8046e18e92b5c2019e8040dffe04fe83c2fe809f6de1e1cfa7ca`.
The release uses the pilot quotas and seed 17. Protect all downstream roles
before finalizing any source selection.

1. Resolve inventory and source revisions with `mmb.collection`. Verify the
   required sensor and site metadata, including DORI's catalogue and deployment.
   `mmb.harvest` reserves validation dates and protects their neighboring days,
   then applies the deterministic role, date, quarter, block and window queues.
   Only one process may write the same provisional stratum.
2. Preserve one 32 kHz lossless master for each accepted source parent. A
   `mmb.queue_screen` prefix can prove overload. Full decoding, channel checks
   and quantization round-trip checks are still necessary for acceptance.
   Reusing a stopped queue requires its immutable partial file and digest.
3. Use `mmb.fingerprint` on supervised parents and the collected audio, then
   `mmb.verify` on the joint set. Examine `mmb.overlap_detail`, quarantine the
   affected parents, and use `mmb.refill` to replay the same selection policy.
   Recompute affected fingerprints and spectral evidence with `mmb.recheck`.
   Repeat the joint comparison. Include renamed, cut, re-encoded, exact-copy
   and unrelated controls. No unresolved match can enter the release.
4. Run `mmb.spectrum` and `mmb.eligibility` for recording-chain support and the
   shared calendar. `mmb.release` freezes the plan, parents, unique window
   index, blind sample and acceptance receipt. Verify 410,400 train and
   21,600 validation windows of 2.5 s. Preserve the single index across bands.
5. Run `mmb.loader_check` on the prescribed smoke set, then a two-GPU pilot.
   Retain parity and frequency-response evidence with the source revision.
   Technical and development-only outputs cannot enter the final comparisons.

## Paired training and evaluation

Use a clean, writable, identical code snapshot per job with `animal2vec/` and
`mmb/` under `SOURCE`. Supply the corpus root containing `release/`, the
controlled downstream input bundle, the SHA-256 of `release/acceptance.json`,
and local scratch space. The wrapper launches one process that owns both A100s.
The following two invocations represent separate allocations with distinct
scratch, source and output directories.

```bash
export PYTHONHASHSEED=17 MMB_FAST_TEACHER=1 MMB_COMPACT_BIAS=1
python -m mmb.production "$SOURCE_A" "$CORPUS" "$CONTROLS" "$LOCAL_A" "$OUT_A" "$WEIGHTS_A" "$ACCEPTANCE_SHA" --bands 16000 8000
python -m mmb.production "$SOURCE_B" "$CORPUS" "$CONTROLS" "$LOCAL_B" "$OUT_B" "$WEIGHTS_B" "$ACCEPTANCE_SHA" --bands 32000
```

Each condition starts from scratch. All band-limited inputs return to the same
32 kHz grid. The optimization schedule has 2,000 warmup updates and cosine
decay to 20,000. Two ranks each see four windows per microbatch with tenfold
accumulation. The teacher uses a checked accelerated attention path when
enabled. The symmetric-bias optimization checks its selected entries against the
uncompacted tensor. Both switches are recorded in the continuation contract.

Keep student, EMA, optimizer, scheduler, queue position and both rank RNG
receipts every 5,000 updates. The driver crosses the midpoint through a
checked reload. For an interrupted run, preserve the failed attempt and supply
the same clean checkpoint/traces cut at an interval, a fresh local scratch
directory, the identical source and index, one band and `--resume STEP`.
A missing or divergent contract must fail. Verify the next IDs, learning rate,
exposure, validation mask, order and initial state across all three bands.
Use the 10,000-step probes only for development. The final frozen student is
the 20,000-step checkpoint.

## Downstream comparisons

The letters P and D denote pretraining and downstream acoustic bandwidth in
kHz. For the CLI supply the corresponding sample rates in Hz. Thus the
P16/D4 cell takes `32000 8000`. Use a separate destination per cell.

```bash
python -m mmb.matrix "$CONTROLS" "$AUDIO" "$ROUTE" "$CELL" "$HEADS" "$SCRATCH" "$STUDENT" "$SHA" 32000 8000 --full-file-sensitivity
python -m mmb.click_metrics "$ROLES" "$CELL/fit" "$CELL/pred" "$SCORES" --full-file-sensitivity
python -m mmb.band_contrasts click "$ROLES" "$CELL_INDEX" "$MATRIX_REPORT"
python -m mmb.resolution_run "$ROLES" "$P16_D16_DIR" "$H3_OUT" --workers 2
```

* Fit all nine pairs, with separate heads on the same roles. The click index
  maps each cell name such as `P16_D4` to absolute `fit` and `score` directories.
  Use `mmb.energy` and `mmb.band_click` for matched signal and log-mel controls.
  The `mel` contrast index uses keys `logmel_8000`, `logmel_16000`,
  `logmel_32000`. H3 keeps the delivered score and multiplicity of every
  decision, checks all regular subsampling phases and compares vector thinning
  both before and after source-only recalibration. Unexpected narrowing uses
  the wide model, head and original threshold.
* `mmb.band_species` and `mmb.hiceas` consume frozen task features. Pass
  `--interim` only for the preselected development analysis. HICEAS uses the
  8 and 16 kHz conditions and never enters the roster ranking.
  Once both wide final students are frozen, use the species option
  `--primary-only` with `--b16` and `--b32` to evaluate the prespecified
  main contrast. Add `--reuse-primary DIR` to the full three-band run to
  verify the locked predictions and avoid refitting these two cells.
  Never tune the remaining checkpoints or heads using that result.
  The fixed L-BFGS budget is 3,000 iterations. If a fit reaches that limit,
  keep the finite estimator on the same candidate grid and retain sklearn's
  warning. Inspect `optimization.inner_limit` for each outer fold and compare
  `optimization.outer_iter` with `max_iter`. Report the number of capped
  inner and outer fits. Non-finite coefficients or probabilities invalidate
  the run. Each completed bandwidth fold saves its choice beside its head.
* Generate owner-side prompts with `mmb.band_prompts`. Use `mmb.band_field`
  and `mmb.field_metrics` mode A for the diagonal and common 16 kHz input.
  The private `field` index maps each cell to `transfer` and `score` directories.
  Check that schedules, prompts, groups and exposure agree across conditions.
  Report any restricted-class sensitivity separately.

## Rebuild the internal release

Run the following in the approved CPU environment. Set `ROOT` to the absolute
run collection, `INDEX` to the sealed release manifest, and `OUT` to a new
directory inside that collection. Keep raw inputs and outputs there. Use two CPU
cores, one BLAS thread per process, and at least 4 GiB of free local scratch.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m mmb.replay "$ROOT" "$INDEX" "$OUT" --workers 2 --scratch /tmp
```

The operator prepares a private UTF-8 JSON object with `version` set to 1,
`internal_only` set to true, `paths` mapping the names below to relative
locations, and `locks` mapping the relative files listed by
`mmb.replay.required_locks(paths)` to frozen SHA-256 digests. Seal these
digests at acceptance. Add a `night` map of roster name to relative click score
directory. Include each of their `scored.json` digests in `locks`. Compare them against the original receipts before use.

| Path key | Product |
| --- | --- |
| `rebuild` | Input index for `mmb.reproduce`, including the expected panel digest |
| `reference` | Product manifest written by the accepted `mmb.internal_report` run |
| `timing`, `perch` | Timing tables and species reference directory respectively |
| `field`, `nested` | Approved field score directories for A and for B/C |
| `controls` | Accepted input plans with species roles and support |
| `primary` | Folder containing the locked primary species comparison |
| `final` | Final transfer directory containing `boing/` and `species/` |
| `click_pairs`, `mel_pairs`, `field_pairs` | Accepted contrast directories with their location maps and scores |

For a resumed build, append `--reuse` followed by the relative path of the
completed `mmb.reproduce` directory. The replay verifies its reconstruction
receipt, index and panel digest, then checks all underlying panel files.
The default command rebuilds that panel from saved predictions. Both modes
check all eight benchmark products against the reference manifest and
recompute paired digital contrasts from target predictions or matched event
counts. The benchmark consumes the accepted auxiliary timing tables and
owner scenario scores. The separate grid diagnostics retain their own
verification receipts. No training step is invoked.

Use `verified.json` as the completion receipt. `benchmark/REPORT.md`,
`diagnostics.svg`, `rates.svg`, `bandwidth.csv` and `ranks_by_variant.csv`
are internal products. The background check in `night.csv` and `night.json`
reports alarms per transferred threshold, all on one shared night. Keep the sensitivity ranks conditional. A successful
replay does not establish annotation coverage or permission to distribute.

### Local scratch for a student click matrix

The default `mmb.matrix` cache stores four float32 source depths on local
disk. With `--compact-cache`, one depth stays on the GPU, another uses host
RAM when the cgroup budget leaves at least 28 GiB spare, and the rest use
local files. The active tensor is reused. Finish every fit and release its
bank before switching depths. Calibration can revisit the selected depths.
Run `python tests/mmb/test_depth_cache.py` with the checkout on `PYTHONPATH`
in the CUDA job before selecting this option. The tests check exact round
trips, incomplete inputs and repeated selection on the same allocation.

Before inference the active slot is released and the CUDA allocator cache
is cleared. This matters when comparing the requested bytes to driver free
memory. If fitting completed before an interruption, run `mmb.matrix` with a
fresh output directory, the original model directory, the same inputs and
`--reuse-fit "$ORIGINAL/fit" --fit-sha256 "$FROZEN_DIGEST"`. Take the digest
from the accepted `fit_complete.json` receipt. Omit `--compact-cache` for
this path. The command checks the input contract, training roles, selections,
weights and seeds before inference. Use the original `fit/` with the new
`pred/` for scoring. Keep both job snapshots for provenance.
