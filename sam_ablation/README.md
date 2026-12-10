# SAM box-refinement ablation

Tests whether prompting the Segment Anything Model (SAM) with the trained
detector's bounding boxes -- then re-deriving a box from SAM's mask --
improves localization accuracy over the detector's raw output, and whether
any gain would be usable on the target wearable hardware.

**Result: no.** Across 2,738 matched detections, every SAM variant
(MobileSAM, SAM-B, SAM-L) *lowers* mean IoU vs. ground truth (0.772 raw ->
0.698-0.705 refined, paired Wilcoxon p<10^-220), worsening localization on
76-78% of individual instances with no exceptions across any of the 20
classes. An oracle control (prompting SAM with the *true* ground-truth box
directly, removing detector error entirely) still only reaches 0.727-0.746
-- confirming this is a genuine shape mismatch between SAM's segmentation
prior and small, flat, largely rectangular printed labels, not an artifact
of detector localization error. SAM inference latency (140-222ms/image
even on a high-end discrete GPU) independently rules out on-device use
regardless.

```bash
python3 run_sam_refinement_ablation.py \
    --detector /path/to/yolov11-tenclasses.pt \
    --data-dir /path/to/leaksafe_test_set \
    --sam-variants mobile_sam.pt sam_b.pt sam_l.pt \
    --out results/sam_ablation.csv
```

Needs `ultralytics` (provides both the YOLO and SAM interfaces). The
`--data-dir` should have `images/` and `labels/` subfolders in YOLO format
-- use `../data_prep/pull_leaksafe_test_set.py` to build this from the
leakage-safe split.
