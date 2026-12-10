"""Accuracy-preservation validation: run Ultralytics' val() (mAP50,
mAP50-95, precision, recall) for each model configuration against the
reconstructed real held-out test set (see reconstruct_test_split.py /
assemble_test_set.py), comparing original .pt checkpoints against their
FP32 and INT8 TFLite exports.

Run locally on the Mac (not the Pi -- this is an accuracy check, not a
speed benchmark, so it doesn't need to run on the target device):
    /tmp/export_venv/bin/python3 validate_accuracy.py [--fraction F]

--fraction lets you do a fast timing/sanity pass on a small slice before
committing to the full 7,337-image test set (RT-DETR's TFLite export in
particular is extremely slow per image; see the paper's latency results).
"""
import argparse
import json
import os
import time

from ultralytics import YOLO, RTDETR

MODELS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
DATA_YAML = os.environ.get(
    "MAVIS_DATA_YAML",
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test_set", "data.yaml")),
)

CONFIGS = [
    ("yolov11n_pt", YOLO, "yolov11-tenclasses.pt"),
    ("yolov11n_fp32_tflite", YOLO, "yolov11-tenclasses.tflite"),
    ("yolov11n_int8_tflite", YOLO, "yolov11-tenclasses_int8.tflite"),
    ("yolov12n_pt", YOLO, "yolov12-tenclasses.pt"),
    ("yolov12n_fp32_tflite", YOLO, "yolov12-tenclasses.tflite"),
    ("yolov12n_int8_tflite", YOLO, "yolov12-tenclasses_int8.tflite"),
    ("rtdetr_pt", RTDETR, "rtdetr-tenclasses.pt"),
    ("rtdetr_fp32_tflite", RTDETR, "rtdetr-tenclasses.tflite"),
    # rtdetr INT8 excluded: export crashes the TFLite interpreter on load (see paper Appendix A)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--only", type=str, default=None, help="comma-separated config names to run")
    ap.add_argument("--out", type=str, default="accuracy_results.json")
    ap.add_argument("--data_yaml", type=str, default=None)
    args = ap.parse_args()

    global DATA_YAML
    if args.data_yaml:
        DATA_YAML = args.data_yaml

    only = set(args.only.split(",")) if args.only else None
    results = {}
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)

    for name, cls, weight_file in CONFIGS:
        if only and name not in only:
            continue
        weight_path = os.path.join(MODELS_DIR, weight_file)
        print(f"\n=== {name} ({weight_file}) ===")
        t0 = time.time()
        try:
            model = cls(weight_path)
            metrics = model.val(data=DATA_YAML, split="val", imgsz=640,
                                 fraction=args.fraction, verbose=False, plots=False)
            elapsed = time.time() - t0
            n_images = int(metrics.box.nc) if hasattr(metrics.box, "nc") else None
            result = {
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "elapsed_sec": elapsed,
                "fraction": args.fraction,
                "speed_ms": dict(metrics.speed) if hasattr(metrics, "speed") else None,
            }
            print(f"  mAP50={result['map50']:.4f} mAP50-95={result['map50_95']:.4f} "
                  f"P={result['precision']:.4f} R={result['recall']:.4f} "
                  f"elapsed={elapsed:.1f}s speed={result['speed_ms']}")
        except Exception as e:
            elapsed = time.time() - t0
            result = {"error": str(e), "elapsed_sec": elapsed, "fraction": args.fraction}
            print(f"  FAILED after {elapsed:.1f}s: {e}")

        results[name] = result
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  (incremental save to {out_path})")

    print("\nAll configs done.")


if __name__ == "__main__":
    main()
