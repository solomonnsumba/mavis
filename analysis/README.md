# Analysis

## `scan_clips_for_dual_detections.py`

Batch-scans a directory tree of extracted frame images, running YOLOv11n
FP32 TFLite (via `ai_edge_litert.Interpreter`), flagging frames where both
a `*_Vial_Label` and `*_Syringe_Label` class fire simultaneously -- i.e.
candidate real-world examples of the exact scenario the wearable is meant
to catch. Used to find and build the short demo clips distributed for
on-device testing (see `../deployment/README.md`).

```bash
python3 scan_clips_for_dual_detections.py \
    --root /path/to/extracted_frames \
    --model yolov11-tenclasses.tflite \
    --workers 32 \
    --out dual_detection_results.json
```

Multiprocessing (default 32 workers) since this is meant to run over a
large frame set (51,978 frames across 36 clip folders in the original run)
quickly on a rented GPU instance's many CPU cores, not on the Pi itself.

Note: the output JSON records frame counts and dual-label frame *paths*
per source clip, not the literal detected class names -- if you need the
actual drug-pairing for a given flagged frame (match vs. mismatch), re-run
detection on that specific frame, or check whichever downstream script
built named demo clips from these results.
