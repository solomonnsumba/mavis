"""Scan every frame in the extracted-clip directories for YOLOv11n (FP32
TFLite) detections, flagging frames/clips where BOTH a vial-label and a
syringe-label are detected simultaneously -- candidates for demo clips.

Parallelized across worker processes (one TFLite interpreter per worker,
each handling a shard of clip folders) to use this instance's many CPU
cores efficiently -- TFLite inference is CPU-only regardless of GPU
availability, so raw core count is what matters here.

Run:
    python3 scan_clips_for_dual_detections.py \
        --root /root/extracted_frames \
        --model /root/yolov11-tenclasses.tflite \
        --workers 32 \
        --out /root/dual_detection_results.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

NAMES = {
    0: 'Fentanyl_Vial_Label', 1: 'Bupivacaine_Vial_Label', 2: 'Ceftriaxone_Vial_Label',
    3: 'Paracetamol_Vial_Label', 4: 'Propofol_Vial_Label', 5: 'Cefazolin_Vial_Label',
    6: 'Suxamethonium_Vial_Label', 7: 'Dexmedetomidine_Vial_Label', 8: 'Atracurium_Vial_Label',
    9: 'Dexamethasone_Vial_Label', 10: 'Fentanyl_Syringe_Label', 11: 'Bupivacaine_Syringe_Label',
    12: 'Ceftriaxone_Syringe_Label', 13: 'Paracetamol_Syringe_Label', 14: 'Propofol_Syringe_Label',
    15: 'Cefazolin_Syringe_Label', 16: 'Suxamethonium_Syringe_Label', 17: 'Dexmedetomidine_Syringe_Label',
    18: 'Atracurium_Syringe_Label', 19: 'Dexamethasone_Syringe_Label',
}
VIAL_CLASSES = {k for k, v in NAMES.items() if v.endswith('_Vial_Label')}
SYRINGE_CLASSES = {k for k, v in NAMES.items() if v.endswith('_Syringe_Label')}

CONF_THRESH = 0.1
NMS_THRESH = 0.45
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}

_interp = None
_inp = None
_out = None


def _init_worker(model_path):
    global _interp, _inp, _out
    _interp = Interpreter(model_path=model_path)
    _interp.allocate_tensors()
    _inp = _interp.get_input_details()[0]
    _out = _interp.get_output_details()[0]


def decode_yolo(result, W, H):
    preds = result[0].T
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
        dets.append({"class_id": int(class_ids[i]), "class": NAMES[int(class_ids[i])],
                     "conf": float(confidences[i]), "box": [bx1, by1, bx1 + bw, by1 + bh]})
    return dets


def process_image(img_path):
    global _interp, _inp, _out
    _, _, IH, IW = _inp["shape"]
    frame = cv2.imread(img_path)
    if frame is None:
        return None
    H, W = frame.shape[:2]
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IW, IH)).astype(np.float32) / 255.0
    img_input = np.transpose(img_resized, (2, 0, 1))[None, ...]

    _interp.set_tensor(_inp["index"], img_input)
    _interp.invoke()
    result = _interp.get_tensor(_out["index"])
    dets = decode_yolo(result, W, H)

    has_vial = any(d["class_id"] in VIAL_CLASSES for d in dets)
    has_syringe = any(d["class_id"] in SYRINGE_CLASSES for d in dets)

    return {
        "path": img_path,
        "n_detections": len(dets),
        "detections": dets,
        "dual_label": has_vial and has_syringe,
    }


def worker_task(args):
    model_path, img_paths = args
    _init_worker(model_path)
    results = []
    for p in img_paths:
        r = process_image(p)
        if r is not None:
            results.append(r)
    return results


def find_images(root):
    """Returns {clip_name: [image_paths]} -- clip_name is the immediate
    parent folder name under root."""
    clips = {}
    for dirpath, _, filenames in os.walk(root):
        imgs = [os.path.join(dirpath, f) for f in filenames
                if os.path.splitext(f)[1].lower() in IMG_EXTS]
        if imgs:
            clip_name = os.path.relpath(dirpath, root)
            clips.setdefault(clip_name, []).extend(imgs)
    return clips


def chunk(lst, n):
    k = max(1, len(lst) // n)
    return [lst[i:i + k] for i in range(0, len(lst), k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="dual_detection_results.json")
    args = ap.parse_args()

    print(f"Scanning {args.root} for images...")
    clips = find_images(args.root)
    total_images = sum(len(v) for v in clips.values())
    print(f"Found {len(clips)} clips, {total_images} total images")

    all_paths = []
    for imgs in clips.values():
        all_paths.extend(imgs)

    shards = chunk(all_paths, args.workers)
    print(f"Dispatching {len(shards)} shards across {args.workers} workers...")

    t0 = time.time()
    with Pool(args.workers) as pool:
        shard_results = pool.map(worker_task, [(args.model, s) for s in shards])
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s ({total_images/elapsed:.1f} images/sec)")

    flat = [r for shard in shard_results for r in shard]

    # group back by clip
    per_clip = {}
    for r in flat:
        rel = os.path.relpath(r["path"], args.root)
        clip_name = os.path.dirname(rel)
        per_clip.setdefault(clip_name, {"frames": [], "dual_label_frames": []})
        per_clip[clip_name]["frames"].append(r)
        if r["dual_label"]:
            per_clip[clip_name]["dual_label_frames"].append(r["path"])

    summary = {}
    for clip_name, data in per_clip.items():
        n_dual = len(data["dual_label_frames"])
        n_total = len(data["frames"])
        summary[clip_name] = {
            "n_frames": n_total,
            "n_dual_label_frames": n_dual,
            "dual_label_fraction": n_dual / n_total if n_total else 0,
            "dual_label_frame_paths": data["dual_label_frames"],
        }

    ranked = sorted(summary.items(), key=lambda kv: kv[1]["n_dual_label_frames"], reverse=True)
    print("\n=== Top clips by dual-label (vial + syringe same frame) count ===")
    for clip_name, s in ranked[:20]:
        if s["n_dual_label_frames"] > 0:
            print(f"  {clip_name}: {s['n_dual_label_frames']}/{s['n_frames']} frames "
                  f"({s['dual_label_fraction']*100:.1f}%)")

    with open(args.out, "w") as f:
        json.dump({"summary": summary, "elapsed_sec": elapsed, "total_images": total_images,
                    "images_per_sec": total_images / elapsed}, f, indent=2)
    print(f"\nFull results saved to {args.out}")


if __name__ == "__main__":
    main()
