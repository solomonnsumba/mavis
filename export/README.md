# Export

Converts the trained PyTorch checkpoints (from `../training/`) to TFLite
for on-device use. Both scripts need a pinned environment -- the
`litert_torch` export path breaks against newer PyTorch releases:

```bash
python3 -m venv export_venv
export_venv/bin/pip install torch==2.12.1 torchvision \
    --extra-index-url https://download.pytorch.org/whl/cpu
export_venv/bin/pip install ultralytics litert_torch
```

## `export_to_tflite.py`

FP32 export of all three checkpoints (YOLOv11n, YOLOv12n, RT-DETR-large).
Run from `../../models/` (wherever the `.pt` files live):

```bash
../mederrors/export/export_venv/bin/python3 ../mederrors/export/export_to_tflite.py
```

## `export_int8_tflite.py`

INT8 post-training quantization export. Needs a calibration dataset first
(`../data_prep/extract_calibration_frames.py`) at `./calib_dataset/images/train/*.jpg`
+ `data.yaml`.

**Known issue:** RT-DETR's INT8 export completes (produces a 33.9MB file)
but crashes with `Fatal Python error: Aborted` at `interpreter.allocate_tensors()`
on load -- reproduced on two independent TFLite runtimes. Treat RT-DETR
INT8 as unusable, not just unbenchmarked.

**Is INT8 worth it?** No, for either nano model, on the Pi Zero 2 W: it
costs ~13 mAP50 points and ~20-24 precision points for essentially no
latency gain on YOLOv11n (ARM Cortex-A53 lacks the SDOT/UDOT hardware
INT8 dot-product instructions INT8 export is supposed to exploit); only
YOLOv12n gets a genuine ~28% speedup from INT8, still at a large accuracy
cost. See `../benchmarking/README.md` for the full numbers -- worth
re-checking on a CM5 or other ARMv8.2+ board, since that instruction-set
gap is architecture-specific, not universal to all ARM devices.
