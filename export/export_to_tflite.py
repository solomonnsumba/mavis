"""Export the three trained MAVIS checkpoints (YOLOv11n, YOLOv12n,
RT-DETR-large, all 10-drug/20-class) to TFLite for on-device benchmarking.

Requires a pinned environment (litert_torch's export path breaks against
newer torch releases):
    python3 -m venv export_venv
    export_venv/bin/pip install torch==2.12.1 torchvision \
        --extra-index-url https://download.pytorch.org/whl/cpu
    export_venv/bin/pip install ultralytics litert_torch

Run from MAVIS/models/:
    ../scripts/export_venv/bin/python3 ../scripts/export_to_tflite.py
"""
from ultralytics import YOLO, RTDETR

EXPORTS = [
    ("yolov11-tenclasses.pt", YOLO),
    ("yolov12-tenclasses.pt", YOLO),
    ("rtdetr-tenclasses.pt", RTDETR),
]

for ckpt, cls in EXPORTS:
    print(f"Exporting {ckpt} ...")
    model = cls(ckpt)
    path = model.export(format="tflite", imgsz=640)
    print(f"  -> {path}")
