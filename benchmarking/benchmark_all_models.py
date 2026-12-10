"""Unified on-device benchmark + detection script for MAVIS.

Runs all three exported TFLite models (YOLOv11n, YOLOv12n, RT-DETR-large,
all 10-drug/20-class checkpoints) against the SAME N uniformly-spaced
frames sampled across the full evaluation video, on this device
(Raspberry Pi), logging per-frame latency, decoded detections, CPU
temperature, and RAM -- for direct, fair cross-model / cross-frame
comparison.

Run ON the Pi:
    ~/tflite_venv/bin/python3 benchmark_all_models.py

Output: results JSON written next to this script, to be pulled back to
the Mac and folded into the paper's results tables.
"""
import time
import json
import os
import numpy as np
import cv2
from tflite_runtime.interpreter import Interpreter

NAMES = {
    0: 'Fentanyl_Vial_Label', 1: 'Bupivacaine_Vial_Label', 2: 'Ceftriaxone_Vial_Label',
    3: 'Paracetamol_Vial_Label', 4: 'Propofol_Vial_Label', 5: 'Cefazolin_Vial_Label',
    6: 'Suxamethonium_Vial_Label', 7: 'Dexmedetomidine_Vial_Label', 8: 'Atracurium_Vial_Label',
    9: 'Dexamethasone_Vial_Label', 10: 'Fentanyl_Syringe_Label', 11: 'Bupivacaine_Syringe_Label',
    12: 'Ceftriaxone_Syringe_Label', 13: 'Paracetamol_Syringe_Label', 14: 'Propofol_Syringe_Label',
    15: 'Cefazolin_Syringe_Label', 16: 'Suxamethonium_Syringe_Label', 17: 'Dexmedetomidine_Syringe_Label',
    18: 'Atracurium_Syringe_Label', 19: 'Dexamethasone_Syringe_Label',
}

CONF_THRESH = 0.1
NMS_THRESH = 0.45
N_SAMPLES = 40
THERMAL_DURATION_SEC = 300  # sustained-load thermal phase, wall-clock, same budget per model
VIDEO_PATH = "/home/pi/inference_files/GH016301.MP4"

MODELS = [
    {"name": "yolov11n", "path": "/home/pi/inference_files/yolov11-tenclasses.tflite", "decode": "yolo"},
    {"name": "yolov12n", "path": "/home/pi/inference_files/yolov12-tenclasses.tflite", "decode": "yolo"},
    {"name": "rtdetr", "path": "/home/pi/inference_files/rtdetr-tenclasses.tflite", "decode": "rtdetr"},
]


def get_pi_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return float(f.read()) / 1000.0
    except Exception:
        return None


def decode_yolo(result, W, H):
    """result: (1,24,8400) -> [x1,y1,x2,y2] boxes in original-image pixels + class + conf, post-NMS."""
    preds = result[0].T  # (8400, 24)
    boxes_raw, scores_raw = preds[:, :4], preds[:, 4:]
    class_ids = np.argmax(scores_raw, axis=1)
    confidences = scores_raw[np.arange(len(scores_raw)), class_ids]
    keep = confidences > CONF_THRESH
    boxes_raw, class_ids, confidences = boxes_raw[keep], class_ids[keep], confidences[keep]
    if len(confidences) == 0:
        return []
    cx, cy, w, h = boxes_raw[:, 0] * W, boxes_raw[:, 1] * H, boxes_raw[:, 2] * W, boxes_raw[:, 3] * H
    x1, y1 = cx - w / 2, cy - h / 2
    cv2_boxes = np.stack([x1, y1, w, h], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(cv2_boxes, confidences.tolist(), CONF_THRESH, NMS_THRESH)
    idxs = np.array(idxs).flatten() if len(idxs) > 0 else []
    dets = []
    for i in idxs:
        bx1, by1, bw, bh = cv2_boxes[i]
        dets.append({"class": NAMES[int(class_ids[i])], "conf": float(confidences[i]),
                     "box": [bx1, by1, bx1 + bw, by1 + bh]})
    return dets


def decode_rtdetr(result, W, H):
    """result: (1,300,6) = [cx,cy,w,h,conf,class_id], already pre-selected (no NMS needed)."""
    preds = result[0]  # (300, 6)
    keep = preds[:, 4] > CONF_THRESH
    preds = preds[keep]
    dets = []
    for cx, cy, w, h, conf, cls in preds:
        cx, cy, w, h = cx * W, cy * H, w * W, h * H
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        dets.append({"class": NAMES[int(cls)], "conf": float(conf), "box": [x1, y1, x2, y2]})
    return dets


def run_thermal_phase(interp, inp, out, frame_input, duration_sec):
    """Repeated inference on a single fixed frame for a fixed wall-clock
    duration, to characterize temperature build-up under sustained load
    (as opposed to the sparse, video-seeking sampling pass, which has gaps
    between inferences and won't show a realistic thermal ramp)."""
    t_start = time.time()
    samples = []
    while time.time() - t_start < duration_sec:
        t0 = time.time()
        interp.set_tensor(inp["index"], frame_input)
        interp.invoke()
        _ = interp.get_tensor(out["index"])
        latency_ms = (time.time() - t0) * 1000
        samples.append({
            "elapsed_sec": time.time() - t_start,
            "temp_c": get_pi_temp(),
            "latency_ms": latency_ms,
        })
    return samples


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    sample_indices = np.linspace(0, total_frames - 1, N_SAMPLES).astype(int)
    print(f"Video: {total_frames} frames @ {fps:.2f}fps, sampling {N_SAMPLES} frames uniformly.")

    all_results = {"video": VIDEO_PATH, "total_frames": total_frames, "fps": fps,
                    "sample_indices": sample_indices.tolist(), "models": {}}

    for mcfg in MODELS:
        print(f"\n=== {mcfg['name']} ===")
        interp = Interpreter(model_path=mcfg["path"])
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        _, _, IH, IW = inp["shape"]

        model_results = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            success, frame = cap.read()
            if not success:
                continue
            H, W = frame.shape[:2]
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, (IW, IH)).astype(np.float32) / 255.0
            img_input = np.transpose(img_resized, (2, 0, 1))[None, ...]

            t0 = time.time()
            interp.set_tensor(inp["index"], img_input)
            interp.invoke()
            result = interp.get_tensor(out["index"])
            latency_ms = (time.time() - t0) * 1000

            if mcfg["decode"] == "yolo":
                dets = decode_yolo(result, W, H)
            else:
                dets = decode_rtdetr(result, W, H)

            entry = {
                "frame_idx": int(idx), "t_sec": float(idx / fps),
                "latency_ms": latency_ms, "temp_c": get_pi_temp(),
                "n_detections": len(dets),
                "detections": dets,
            }
            model_results.append(entry)
            det_str = ", ".join(f"{d['class']}({d['conf']:.2f})" for d in dets) or "none"
            print(f"  frame {idx:5d} (t={idx/fps:6.1f}s): {latency_ms:8.1f} ms | temp={entry['temp_c']} | {det_str}")

        latencies = [r["latency_ms"] for r in model_results]
        summary = {
            "n_frames": len(model_results),
            "mean_ms": float(np.mean(latencies)), "std_ms": float(np.std(latencies)),
            "min_ms": float(np.min(latencies)), "max_ms": float(np.max(latencies)),
            "median_ms": float(np.median(latencies)),
        }
        print(f"  Summary: mean={summary['mean_ms']:.1f}ms std={summary['std_ms']:.1f}ms "
              f"min={summary['min_ms']:.1f}ms max={summary['max_ms']:.1f}ms")

        # Sustained-load thermal phase: repeat inference on the first sampled
        # frame for a fixed wall-clock duration, logging temp over time, to
        # capture the actual thermal build/ramp/steady-state under continuous
        # load (the sampling pass above has gaps -- video seeks -- between
        # inferences and cools between them, so it under-represents worst case).
        print(f"  Thermal phase: {THERMAL_DURATION_SEC}s sustained inference...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sample_indices[0]))
        _, therm_frame = cap.read()
        th_img = cv2.cvtColor(therm_frame, cv2.COLOR_BGR2RGB)
        th_resized = cv2.resize(th_img, (IW, IH)).astype(np.float32) / 255.0
        th_input = np.transpose(th_resized, (2, 0, 1))[None, ...]
        thermal_samples = run_thermal_phase(interp, inp, out, th_input, THERMAL_DURATION_SEC)
        temps = [s["temp_c"] for s in thermal_samples if s["temp_c"] is not None]
        thermal_summary = {
            "n_inferences": len(thermal_samples),
            "start_temp_c": temps[0] if temps else None,
            "end_temp_c": temps[-1] if temps else None,
            "max_temp_c": max(temps) if temps else None,
            "delta_temp_c": (temps[-1] - temps[0]) if len(temps) >= 2 else None,
        }
        print(f"  Thermal summary: start={thermal_summary['start_temp_c']}C "
              f"end={thermal_summary['end_temp_c']}C max={thermal_summary['max_temp_c']}C "
              f"delta={thermal_summary['delta_temp_c']}C over {thermal_summary['n_inferences']} inferences")

        all_results["models"][mcfg["name"]] = {
            "summary": summary, "frames": model_results,
            "thermal_summary": thermal_summary, "thermal_samples": thermal_samples,
        }

        # save incrementally after each model in case of interruption
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_results.json")
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"  (incremental save to {out_path})")

    cap.release()
    print("\nAll models done.")


if __name__ == "__main__":
    main()
