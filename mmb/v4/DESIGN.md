# MarineMammalBench v4 study design

This is the **methods** companion to the [v3 protocol](../protocol.json).
V3 outcomes were already known when we specified the follow-up. Reuse the
frozen roles, hypotheses and prediction sets where their definitions match.
Interpret comparisons added after looking at an outcome as exploratory.
Keep an immutable dated protocol amendment for each such change.

## Questions and comparisons

| Question | Change | Hold fixed | Primary comparison |
| --- | --- | --- | --- |
| Do encoder choices survive a change in split? | Which recordings can cross folds | Clips, labels, encoder weights and probe family | Paired accuracy gap and rank reversals |
| Does fine timing survive transfer? | Timestamp lattice, head and digital band, in separate contrasts | Source selection, target groups, tolerances and exposure | Two transfer directions, common timing cohort |
| Does selection during self-supervision help? | Replace training examples within the same group | Groups, validation, slot order, steps, initialization and masking schedule | Species accuracy and HICEAS AP |
| Does access to more unique audio help? | Uniformly sample from two nested pools | Source mixture, model, validation and number of draws | Same two downstream endpoints |

Use the [v3 data contract](../INPUTS.md). Obtain access and check licenses
separately for each asset. The code contains no authorization to process
or release private material. Keep all owner-derived outputs, including
ranks combining them with other data, inside the approved environment.

## Split stability

Watkins species classification uses 1,579 clips, 29 species and 146 original
tapes. Assign connected components of tape IDs and equal decoded PCM to
one of five outer folds. The clip comparison keeps PCM duplicates together
but allows related clips from a tape on opposite sides. Use three grouped
inner folds and choose depth and C there. Repeat train-only scaling and
fitting for each fold. Pool out-of-fold decisions for accuracy and macro-F1.
Keep the linked group as the unit of uncertainty in **both** conditions.

Preserve finite predictions at the prespecified 3,000-iteration limit.
An exploratory sensitivity check added after inspecting optimization logs
allows up to 12,000 iterations in both sampling conditions. Reselect using
the original inner-fold rule, record selection changes, changed outer
predictions and exhausted fits, and retain the original primary estimates.

The retrospective recording check counts overlap of tape, tape and species,
PCM and species alone in training for each test item. Compare four controls
using only training information, with a training-majority fallback for
unknown keys. These are class prior, tape ID lookup, acquisition format
lookup and a one-feature classifier using duration capped at three seconds.
The lookup estimates how much identifying information is available. An
encoder has no tape ID input.

Use the same common digital input where supported. A time-resolved model
contributes the nearest upper quarter, half, three-quarter and last block.
Remove special positions, average frequency within a time point, and pool
valid centres. Sweep C over 0.01, 0.1, 1 and 10. A single-vector interface
has only one depth. Padding never defines extra target time. Track
resampling, support, short-input fallback and original recording bandwidth.

| Panel | Membership | Interpretation |
| --- | --- | --- |
| 8 | AVES, BEATs, Dasheng, HuBERT, OceanBEATs Stage 1, SSAST Frame and Patch, wav2vec 2.0 | Fixed v3 comparison |
| 10 | Add BirdAVES and EAT-Base | Extended sensitivity |
| 15 | Add OpenWhistle, OceanBEATs Stage 2 and the three ESP-AVES2 variants | Reference only |
| 18 | Add BirdNET+, Google Multispecies Whale and Perch 2.0 | Species and supported clip tasks only |

Pretraining provenance can be incomplete. Report possible overlap for each
task. Flag the use of Watkins in ESP-AVES2 training, BEANS in Perch model
selection, HICEAS connections for OceanBEATs, and the in-domain status of
OpenWhistle on its own material. Keep developmental, specialist and historical
controls separate. Do not treat pretraining access to unlabelled audio as
proof of supervised tuning on a benchmark.

For complete systems, average midranks with weights 1 and 1 for the two
click transfers, 2 for call presence, 4 for linked species accuracy and 4
for call type. Divide by 12. Lower is better. A separate open-task comparison
retains only the two click transfers and species with weights 1, 1, 4.
Always rerank within the declared set. For incomplete rows report supported
tasks without imputing missing ranks. Report pair reversals, ties, Kendall
tau-b, protocol sensitivity and rank uncertainty.

## Click event detection

* Use 39 positive and 43 background WAVs from Dominica and 38 WAVs from
  Watkins on 11 dates. Keep source training, development and calibration
  separate. Evaluate D to W on the held-out 38 WAVs and W to D on eight
  WAVs with ten Watkins source rotations. The latter is retrospective.
  Use seeds 5, 11 and 23 for the head. Keep target labels away from
  fitting, suppression, threshold search and checkpoint selection.
* Transfer the source settings unchanged. Match at most one event to one
  point, including the tolerance boundary. Count extra detections. Report
  precision, recall, F1, AP and detections per hour on a separate background
  night. Leave undefined precision missing. Full-file metrics **assume**
  all unmarked time can be treated as negative. Independent verification
  of exhaustive coverage is a separate check.
* For a diagnostic workload curve, keep the common head and the selected
  suppression radius. Replay the fixed grid from 0.01 through 0.99 in
  steps of 0.01 on each transfer cohort and the same single background
  night. Average metrics by fit at the same numerical threshold. Separately
  report the original source-selected settings, which can differ across
  fits. Alarm counts on one provider-labelled night do not establish a
  false alarm budget for unseen recordings. Keep target outcomes out of
  threshold selection.
* At 20 ms use all eligible recordings. Compare 20 and 2.5 ms on the
  same verified alignments (37 Watkins recordings). Separate changes
  in predictions from timestamp rounding of identical detections. Report
  common 1.25 ms and native heads separately. Probe the quarter of a
  160 ms cell containing a single click. Use half-open cells. For
  OpenWhistle the first centre is 600/44,100 seconds, stride 960/44,100.
  A cell has seven or eight centres. The one-token control takes the
  nearest to the middle, preferring the earlier centre at a tie.
  Stride alone does not measure effective temporal resolution.
* Cross pretraining and downstream digital rates of 8, 16 and 32 kHz on
  identical eligible inputs. Report each denominator. Narrower input meets
  the 0.02 loss margin only if the lower paired confidence limit for narrow
  minus wide exceeds -0.02. Equality is inconclusive. This tests digitally
  imposed bandwidth. The acoustic response of the original equipment can
  impose an earlier limit.

### Simpler detectors

Use the [Bermant, Brickson and Titus method](https://www.biorxiv.org/content/10.1101/2022.10.12.511740v2.full)
and their [implementation](https://github.com/colossal-compsci/SSLUnsupDet/tree/b771a2147fff8f8a072c7c0d2db8296f28ce0450)
as references. Fit a separate model from unlabelled **training WAVs only**
for each direction, rotation and seed. Split parents before sampling.
Use the same 32 kHz master, resample to 48 kHz and high-pass at 3 kHz.
Upsampling cannot recover frequencies over 16 kHz. Four 128-channel
convolutions with kernel/stride pairs 8/4, 6/3, 4/2 and 4/2 lead to
a 32-dimensional projection. Contrast neighbouring representations against
permutations within the same window. Sample by duration, 12,500 examples
per epoch for 50 epochs, batch 64, SGD at 0.0001 with momentum 0.9.
Score adjacent squared distances using tanh scaled by 0.1, map their physical
centres to the common grid and calibrate on the source. Compare to RMS and
a random network with training-only BatchNorm statistics. Matching all
random seeds and inspecting exact calibration thresholds are follow-up
diagnostics. This offline transfer protocol makes no latency claim.

A separate Python reference uses the [Project CETI echo detector](https://github.com/Project-CETI/click-detector/tree/5fe1e821a10ead4f1c4832bbeca6ea2704137279).
Use its upstream coefficient tables separately. Keep fixed first-stage
Teager candidates, the series detector and the exploratory source-calibrated
variant distinct. Keep the original implementation alongside the phase and
band filter sensitivity checks. An approximate filter or a different set
of peaks can change a sequence decision. Numerical equivalence with MATLAB
would require matched reference outputs. A hard decision alone has no AP
curve. The detector targets sequences, which limits interpretation on
short clips and isolated clicks.

## What enters a training step?

The reference 300 h release has five families (BOEM, DORI-ONC, MBARI,
SanctSound and Orcasound). Its group-disjoint 285 h train and 15 h validation
contain 410,400 and 21,600 windows of 2.5 s. Do not resample validation.

1. Compute DC-removed dB RMS, band power, spectral contrast, spectral flux
   and impulsiveness on the 16 kHz view. For each feature use group median
   and 1.4826 times MAD with feature-specific floors and clip to ±4. Use
   weights 0.10, 0.10, 0.30, 0.25, 0.25. Demote near silence below -90 dB.
   The simple energy comparison uses RMS alone.
2. Keep half of the positions. Replace the other half using the highest
   quarter **within the same group**, rounded up, with two passes without
   replacement. Keep the slot's order, rank and mask. Check the histogram
   and swap replacement positions inside the group to reduce repeated
   windows within a training step. Audit repeated and unique exposure
   separately. A high score can also indicate vessels, rain or recording
   artifacts.
3. Evaluate contact with independently marked intervals in the overlapping
   [DORI-ONC training data](https://huggingface.co/datasets/DORI-SRKW/DORI-ONC).
   Exclude pseudo-labels and ambiguous labels. Report hits, covered time
   and distinct windows. Missing marks are unlabelled. Also measure the
   response of a frozen whale model, with no feedback into selection.
   Neither measure yields the proportion of animal-free sound in the pool.

For an exploratory budget analysis, rank the existing scores within
training groups and, separately, across the training portion of DORI-ONC.
Retain expected fractions of 1, 2, 5, 10, 20, 25, 50, 75 and 100 percent,
sharing the remaining mass equally across ties at the cutoff. Estimate
the fraction of known annotated time retained without repeats. Contrast
this with the share of marked seconds actually presented over 20,000
steps, which includes repeats. Hold scores and inclusion probabilities
fixed during paired group resampling. Keep the denominator specific to
each draw. The by-taxon and leave-one-taxon-out analyses are post hoc.
Before decomposing contributions, verify that the per-window durations
add to the union across taxa. Never remove acoustic inputs as part of the
analysis. No samples from the diagnostic enter a new training run.

| Arm | Initialization | Training distribution | Control |
| --- | --- | --- | --- |
| A | Archived Sinc animal2vec | Uniform permutation | 16 kHz view at 10k and 20k steps |
| B | Same architecture and seed 17 | Group-matched activity | Pair with A with the same training slots |
| C | BEATs AS-2M student and frozen teacher | Uniform, activity, RMS | Pair within seed 17 and compare to the unadapted encoder |
| D | Same BEATs pair | Nested smaller and larger pools | Uniform, equal source/preparation proportions and seed 17 |
| E | Deferred repeat of C | Same three policies | Separate replication with seed 29 |

At 20,000 updates with 80 windows per update each arm draws 1,600,000
examples, or 1,111.1 h **including repeats**. Keep the v3 optimizer, mask,
warmup and EMA contract for A/B. For C/D/E, replace 90 of the 120 16 by 16
patches before positional convolution and regress to normalized last-layer
targets at masked positions. Use AdamW, peak 0.00002, 2,000 warmup updates,
cosine decay to zero, weight decay 0.01 and gradient norm clip 1. The
teacher is fixed. Cache only on the worker where possible. Verify restored
state before continuation.

D uses additional verified 16 kHz DORI-ONC and [Pacific Sound](https://registry.opendata.aws/pacific-sound/)
material. Validate parent receipts, audio and fingerprints against other
parents and the held-out bank. Retain the union of quarantines. Cap at
five hours per station-day with adjacent-day embargo and no reuse of
the original calendar. Maximize feasible hours without outcomes, choosing
validation days by training time lost per validation hour. Aim for
700 extra hours, try successively smaller 20-hour increments down to 600 h
if needed. Preserve 5% separately and keep the original 15 h for common
validation. Draw the 285 h subset proportionally from the same full train.
The comparison concerns more data in the BEATs adaptation recipe. A direct
comparison against the original release would change the source mixture.

Freeze 10k development probes (last block, C = 1 for species and the
predefined HICEAS development grid). Complete 20k without
early stopping based on these probes. Evaluate matched species clips with
sufficient rate and independent tape support, and binary HICEAS detection
on whole held-out dates. Use the same test examples and the same resamples
in each pair. Report the seed 17 comparison on its own.
Only combine matched seeds if a separate replication is completed.
Head seeds and adaptation seeds are distinct. For secondary transfers
evaluate the selected depth for clicks, all species clips and the additional
supported tasks. Do not use their scores to choose an arm.

### When to consider a larger training pool

Decide on development recordings using the two matched 20k snapshots.
Fit last-block probes with fixed C = 1 on both tasks, including HICEAS.
Use 721 training clips and 288 development clips in the first inner split
of the first outer fold. Use 26 training and six development dates for
HICEAS. Omit one development group at a time when computing the difference.
An increase of at least one percentage point on either accuracy or AP
qualifies if the other loss is less than one point and the gain stays
positive in at least 80% of the omissions on the improved task. Count
undefined omissions in the denominator. The 10k values are descriptive.
This resource decision rule was specified before seeing D. It is not an
inferential test. A subsequent 3,000 h study would need a matched 1,000 h
control with the same source mixture, and at least 51,300 updates to cover
2,850 training hours once at the same batch size.

### Learning to select 300 hours

The [locked selector protocol](SELECTOR.md) adds a matched pair to A–D.
It measures enrichment using human intervals on dates outside selector
fitting and checks whether changing the selected windows improves
transfer. The uniform control samples the same number of distinct
windows in every stratum. Both arms exclude the original DORI training
pool and reserved dates. They use the same teacher, optimization horizon,
position order and masks. This comparison has its own success criteria
and does not affect the scale decision or rerank the original encoders.

### Secondary comparisons

Evaluate both frozen animal2vec arms on the common 16 kHz species clips
and whistles. Interpolate to the existing 32 kHz model grid and keep only
valid centres for pooling at blocks 4, 8, 12 and 16. Apply the same nested
probe protocol as for the reference encoders. Keep these rows separate.
Run the three clip-only whistle systems twice with their own unchanged
backends, first using the 44.1 kHz view and then the common 16 kHz view.
The native OpenWhistle clock stays the same in either case. Compare
paired outcomes on each task and use one row per system in the panel.

## Additional evaluation data

* [OpenWhistle classification](https://huggingface.co/datasets/dolphinteam/OpenWhistle-Classification-Finetuning)
  has six balanced or ten imbalanced types. Use accuracy and macro-F1.
  [Detection](https://huggingface.co/datasets/dolphinteam/OpenWhistle-Detection-Finetuning)
  uses 0.5 s windows with AP, AUROC and validation-threshold F1. Hold
  out sessions, verify exact PCM separation within each task, fit separate
  probes and select C and layer on validation. Break equal maximum F1
  thresholds in favour of the higher one. Keep the common 16 kHz view
  and native-rate controls separate. These tasks can share recordings.
* On [San Juan](https://zenodo.org/records/15390884), compare killer whale
  and humpback clips to the supplied negative category using the central
  2.5 seconds. Freeze score normalization on train. Report validation and
  test separately. Missing session identities limit independence.
* [WhaleSounds](https://huggingface.co/datasets/monster-monash/WhaleSounds)
  is low-rate and has an unknown-sound class. Compare the supplied folds
  to purging exact test duplicates from training for each fold, keeping
  test unchanged. Session overlap may remain. [Bremer Canyon](https://zenodo.org/records/4996664)
  provides positive examples. These alone cannot identify precision.
* When permitted, separately measure transfer of a source catalogue to
  recordings by day. Use duration F1 and AP for presence and macro-F1 on
  reference boundaries for type. Keep leave-one-day-out adaptations
  distinct from source-only transfer. Never release derived results without
  the owner's approval.

* [Baleen whale calls](https://doi.org/10.5061/dryad.x0k6djj2d) are an
  independent metadata audit. Only source training examples with eligible
  human annotations are candidates for future learning. Keep the provider's
  evaluation set separate. A missing box is not a negative. Exclude the
  separate workflow evaluation set from both roles.

## Uncertainty

Use 10,000 paired whole-group resamples with PCG64 seed 2027 and percentile
95% intervals. Groups are linked tapes, target dates, encounters or WAVs,
sessions or recording days as defined by the task. Average the metric of
each repeated fit on the same group draw. A rotation creates no additional
target data. Report undefined draws, including those with missing true
classes for macro-F1. Intervals condition on the fitted models. Treat the
many secondary contrasts as descriptive. Preserve initial estimates beside
any diagnostic changes in calibration, filter implementation or sample
restriction.
