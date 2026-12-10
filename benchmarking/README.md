# Benchmarking

Scripts that produced the on-device numbers reported in the BMC
2026 papers. All designed to run **on the Raspberry Pi** (`~/tflite_venv/bin/python3 <script>.py`,
a dedicated venv), reading models and video from `~/inference_files/`.

## The headline numbers (Pi Zero 2 W, from `benchmark_all_models.py` / `benchmark_int8_models.py`)

| Model | Latency (mean, N=40) | mAP50 | mAP50-95 |
|---|---|---|---|
| YOLOv11n FP32 TFLite | 1,903.6 ms | 0.826 | 0.430 |
| YOLOv12n FP32 TFLite | 3,697.7 ms | 0.835 | 0.433 |
| RT-DETR FP32 TFLite | 96,745.2 ms | 0.826 | 0.464 |
| YOLOv11n INT8 TFLite | 1,969.5 ms | 0.696 | 0.303 |
| YOLOv12n INT8 TFLite | 2,662.0 ms | 0.699 | 0.290 |
| RT-DETR INT8 TFLite | crashes on load (`allocate_tensors()`, `Fatal Python error: Aborted`) | -- | -- |

**Best speed/accuracy/robustness tradeoff: YOLOv11n FP32 TFLite.** Best
accuracy-preservation of any export, lowest latency of the FP32 exports, no
crash risk. This is the default model in `../deployment/mavis_realtime_mismatch.py`.
RT-DETR is more accurate on paper but categorically impractical at 96.7s/frame
on the Zero 2 W -- worth re-timing fresh on a CM5 or similar (materially
faster board) if accuracy matters more than latency for a given deployment,
since a big enough CM5 speedup could plausibly bring it into a usable range
while keeping its accuracy edge.

## Scripts

- **`benchmark_all_models.py`** -- the formal benchmark: latency (N=40 real
  frames from the evaluation video) + a 300s sustained-load thermal check
  (reads `/sys/class/thermal/thermal_zone0/temp`) for all three FP32
  models. No CLI args -- edit the `MODELS` list at the top to change which
  checkpoints/paths it runs.
- **`benchmark_int8_models.py`** -- same pattern, INT8 variants (RT-DETR
  excluded, see above).
- **`validate_accuracy.py`** -- accuracy-preservation check: runs
  Ultralytics' `val()` for each `.pt`/FP32/INT8 configuration against the
  reconstructed held-out test set. Run **locally** (not on the Pi -- this
  is an accuracy check, not a speed benchmark). `--fraction F` for a fast
  sanity pass on a slice before committing to the full ~7,337-image set.
- **`format_results_for_paper.py`** -- turns `benchmark_results.json` (`scp`'d
  back from the Pi) into LaTeX table rows.
- **`detect_tflite.py`** / **`detect_tflite_lowconf.py`** -- single-image
  detection with real NMS postprocessing, at confidence 0.25 / 0.1
  respectively. The low-conf variant is a diagnostic only, not used for any
  reported number.
- **`sample_video.py`** -- early exploratory script (15 evenly-spaced
  frames, per-frame latency/detections), superseded by `benchmark_all_models.py`.
  Kept for reference.
- **`verify_inference.py`** / **`verify_tflite.py`** -- early sanity-check
  scripts confirming a given checkpoint loads and produces plausible output
  at all, before any real benchmarking.
