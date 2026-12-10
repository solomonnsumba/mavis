"""INT8 post-training quantization export for all three MAVIS checkpoints.

Unlike the accuracy-preservation validation (blocked on official test-set
access, since that needs ground-truth labels), INT8 calibration only needs
representative *images* -- so this can be done now using real frames
sampled from the evaluation video (see extract_calibration_frames.py).

Requires the same pinned export environment as export_to_tflite.py
(torch==2.12.1, ultralytics, litert_torch).

Expects a calibration dataset at ./calib_dataset/ with structure:
    calib_dataset/images/train/*.jpg
    calib_dataset/data.yaml

Run from MAVIS/models/:
    ../scripts/export_venv/bin/python3 ../scripts/export_int8_tflite.py
"""
import os
from ultralytics import YOLO, RTDETR

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "models"))
DATA_YAML = os.path.join(_HERE, "calib_dataset", "data.yaml")

EXPORTS = [
    (os.path.join(_MODELS_DIR, "yolov11-tenclasses.pt"), YOLO),
    (os.path.join(_MODELS_DIR, "yolov12-tenclasses.pt"), YOLO),
    (os.path.join(_MODELS_DIR, "rtdetr-tenclasses.pt"), RTDETR),
]

for ckpt, cls in EXPORTS:
    print(f"INT8 exporting {ckpt} ...")
    model = cls(ckpt)
    # Ultralytics deprecated int8=True in favor of quantize=8 (static INT8,
    # int8 weights + int8 activations, requires calibration `data`).
    path = model.export(format="tflite", imgsz=640, quantize=8, data=DATA_YAML)
    print(f"  -> {path}")
