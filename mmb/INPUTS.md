# Inputs, access and verification

The acquisition log and immutable per-file receipts belong with the approved
data. The table records entry points reviewed on 2026-12-12. It is a guide to
requesting the original material. An open download alone does not establish
permission to mirror the sound, labels, derived recordings or weights.

| Input | Obtain from | What to verify before use |
| --- | --- | --- |
| Dominica clicks | [IEEE DataPort](https://doi.org/10.21227/078x-0h20) | Use provider access, preserve original WAV, point annotations, filters and channel identity. Check the coverage of any claimed negative intervals. |
| Watkins species | [BEANS distribution](https://storage.googleapis.com/ml-bioacoustics-datasets/watkins.zip) | Keep tape identity, archived source rates, class support and connected duplicate groups across folds. |
| Watkins clicks | [Preparation resources](https://github.com/colossal-compsci/SSLUnsupDet) and approved archive audio | Pair the original WAV, distributed audio and Raven tables by ID and digest. Use the documented zero-shift case only for the main tolerance. |
| Boing presence | [BEANS project](https://github.com/earthspecies/beans) | Use the HICEAS release and day split. Preserve the supplied 22,050 Hz signal. Only the 8/16 kHz pair is eligible. |
| Catalogue and field transfer | Owner-run only | No audio, labels, IDs, results, private weights or derived rankings are distributed here. Run the scorer and internal report on the approved site. |
| SanctSound | [NOAA InPort](https://www.fisheries.noaa.gov/inport/item/80342) | Cite NOAA and the applicable deployment. Check the catalogued time span, frequency and use terms for each source. |
| Northern Gulf Rockhoppers | [NCEI collection](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncei.pad%3ABOEM_NGoMexPAM_Raw_Audio) | Retain the [collection DOI](https://doi.org/10.25921/5zsb-7z22), deployment identifiers, recorder identity and applicable conditions. |
| DORI-ONC | [Dataset](https://huggingface.co/datasets/DORI-SRKW/DORI-ONC), [curation paper](https://arxiv.org/abs/2602.09295), [ONC policy](https://www.oceannetworks.ca/data/data-policy/) | Credit DORI for curated labels (CC BY 4.0). Check the audio license by instrument, original record and DOI. Partner data can have different terms. Use revision `0abd944798351c1e251dd4c37c25e5c86ee13d71`. |
| MARS | [MBARI Pacific Sound](https://registry.opendata.aws/pacific-sound/) | Credit MBARI under CC BY 4.0. Use the scheduled hydrophone and source months. |
| Orcasound | [Orcasound registry](https://registry.opendata.aws/orcasound/) | Follow the listed CC BY-NC-SA 4.0 terms and preserve original object revisions. Channels are zero-based, Port Townsend 1 and Sunset Bay 0. |

For every asset the owner-side ledger should retain the provider, original URI,
revision or generation, date, checksum, channel, valid bit depth, recording
limits, attribution, permitted use, and allowed transfer method. Keep separate
entries for sound, labels, identifiers, predictions, checkpoints and reports.
A file derived from an owner-only input stays in the owner environment.
For model dependencies see [weights.lock.json](weights.lock.json). The lock
identifies individual source files. Fetch each under the original provider's
terms and load serialized models only after authenticating the source and hash.

## Internal preparation

`mmb.prepare` accepts the bench root with `dominica/raw`,
`beans_watkins/extracted`, `beans_hiceas/extracted`, a separate root for the
approved catalogue, a Watkins audio root, and a review table root. The latter
contains the v3 data views, archive-parent and eligibility tables and the
supplied day/group assignments. Do not infer these from file order.
The cohort, parent links and label dates are required inputs to the experiment.
A checkout with no input bundle can run the synthetic test suite.

An approved operator sets `MMB_FIELD_SPEC` to the absolute path of the owner
contract and `MMB_FIELD_SHA` to its SHA-256. The JSON is version 1 and uses
positive integer fields `files`, `days`, `events`, `isolated`, `pairs`,
`clips`, `background`, a positive duration `seconds`, eleven positive counts
in `support` in catalogue order, and `manifest` with the source digest.
`mmb.owner` checks the contract. Never commit the actual values. The offline
reconstruction command reads the same contract through the local index.

Before any model fit, check receipts for channel, duration, expected label
support, missing material, duplicates, date ownership, and split leakage.
`mmb.pack` and `mmb.routing` separate model-facing anonymous inputs from
truth and retrieval keys. Training and inference workers should receive only
the files necessary for their phase. Preserve the absolute source locations
in the private provenance ledger and remap them when moving a permitted bundle.

## Independent listening

`mmb.listening` prepares A and B offline tasks and a private mapping. Give each
listener exactly one packet. Return final JSONL files to the coordinator
separately. Keep mapping files away from the listeners. `mmb.reader_agreement`
checks both returns before joining them. Never use agreement as a replacement
for undisputed complete negative coverage. Do not change the original point
annotations or select thresholds from the listening results.
