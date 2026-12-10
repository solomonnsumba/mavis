# Data preparation

Everything here operates on data that lives in a private cloud storage
bucket (contact the corresponding author for access and the exact
location -- see the top-level README's Data and model access section for
why the path isn't published here) and was run either locally
or on a rented Vast.ai GPU instance for the compute-heavier steps. Run in
this order for a from-scratch rebuild; skip ahead if you only need a later
stage and already have its inputs.

## 1. `reconstruct_test_split.py`

Reconstructs the *exact* train/val split the original training notebook
(`../training/YOLOandRTDETR_tenclasses.ipynb`) used, from the raw per-batch
CVAT annotation exports, without needing to re-run the notebook. Reproduces its class remapping
(50-class raw annotations -> the 20-class taxonomy used everywhere else in
this repo) and its `i % 2` even/odd frame-index train/val assignment.

Output: `test_split_manifest.json` and `train_split_manifest.json` -- lists
of `{batch, basename, bucket_path, label_lines}` per image, not the images
themselves (those are large; fetched separately, see step 2).

```bash
python3 reconstruct_test_split.py
```

## 2. `assemble_test_set.py` / `assemble_train_set.py`

Given a manifest from step 1, assembles an actual local YOLO-format dataset
folder (`images/`, `labels/`, `data.yaml`): copies images that are already
on local disk (from an earlier download), and downloads only the remainder
from the bucket. Run locally, not on a rented instance (assumes a local SSD
mount).

```bash
python3 assemble_test_set.py
python3 assemble_train_set.py
```

## 3. `upload_reconstructed_dataset_to_bucket.py`

Mirrors the assembled train/test folders into one consolidated bucket
location, doing a
bucket-to-bucket copy for images that already exist under their original
per-batch path (no round-trip through the local machine) and uploading only
the genuinely-missing remainder from local disk.

```bash
python3 upload_reconstructed_dataset_to_bucket.py --split test
python3 upload_reconstructed_dataset_to_bucket.py --split train
```

## 4. `resplit_clipsafe.py` -- the leakage-safe resplit

**Why this exists:** the original notebook's split assigns literal
even/odd *frame indices* within each source recording to train vs. val.
Filenames like `G0021625`, `G0021627`, `G0021629`, ... increment by as
little as 1-2 between consecutive extracted frames of the *same* recording
-- so the original split can place near-duplicate, temporally-adjacent
frames on both sides. That's fine(ish) for detector mAP over many boxes,
but it inflates any per-example evaluation (e.g. a classifier, or a
per-instance IoU comparison) where a near-identical example one frame away
is essentially the same example on both sides of the split.

This script re-splits at the **clip/recording level** instead: groups every
image into a "clip" (a run of frames almost certainly from the same source
recording, detected via gaps in each recording's own frame-numbering
sequence), then assigns whole clips to train/test (greedy size-based
packing toward a target train fraction) so no recording ever contributes
frames to both sides. One clip that is the *sole* source of a rare label
class gets a special internal buffered split instead of being assigned
whole to one side (see `SPECIAL_CLIP` / `split_special_clip` -- otherwise
that class would have zero representation on whichever side didn't get the
clip). A `rescue_class_coverage` pass then double-checks every class has
minimum representation on both sides and fixes it by moving the smallest
qualifying clip if not.

```bash
python3 resplit_clipsafe.py --train-frac 0.8 --min-test-count 3
```

Output: `clip_assignment.json` (which clip went to which split) plus
`{train,test}/{images,labels}/` as symlinks to the already-downloaded files
(no image data duplicated).

**`search_clipsafe_seed.py`** was a diagnostic used while building the
rescue logic above (checks whether shuffling the tie-break RNG seed changes
which clips get rare classes -- it doesn't, since the packing is
deterministic except for ties among equal-size clips; kept for reference,
not part of the normal pipeline).

## 5. `pull_leaksafe_test_set.py`

For a downstream experiment that only needs the *test* side of the
clip-safe split (e.g. because it evaluates a frozen model with no
training) -- reconstructs exactly which images belong to it from
`clip_assignment.json` and pulls just those (images can live in either the
original train/ or test/ bucket folder, since the clip-safe split is a
different partition than the one those folders were named for). Handles
the same `SPECIAL_CLIP` case as step 4.

```bash
python3 pull_leaksafe_test_set.py
```

## 6. `build_mederrors_baseline_dataset.py` / `..._instance.py`

Converts the clip-safe train/test sets into the format the `mederrors`
two-stage architecture expects (see `../training/README.md`): two
binary-presence detector datasets (single collapsed class each, for vial
labels and syringe labels) and two per-crop classifier datasets (drug
identity, 10 classes + a sampled "background" class). `_instance.py` is the
version meant to run directly on a rented GPU instance (reads from
`/workspace/...`); the non-`_instance` version is the local/SSD variant.

```bash
python3 build_mederrors_baseline_dataset_instance.py --split train
python3 build_mederrors_baseline_dataset_instance.py --split test
```

## 7. `extract_calibration_frames.py`

Samples a small representative frame set for INT8 post-training
quantization calibration (used by `../export/export_int8_tflite.py`).
