"""Core ablation: does prompting SAM with
a trained detector's bounding box, then re-deriving a box from SAM's mask,
improve localization (IoU vs. ground truth) over the detector's raw box?

For each ground-truth-labeled instance in the leak-safe test set:
  1. Run the trained detector (YOLO11n by default) on the image.
  2. Greedily match the highest-IoU same-class prediction to this GT box
     (a GT box with no same-class prediction is a detector miss -- skipped
     from the refinement comparison, but counted separately).
  3. raw_iou = IoU(matched prediction, GT).
  4. For each SAM variant: prompt SAM with the matched prediction's box,
     take the top mask, derive an axis-aligned box from its contour,
     sam_iou = IoU(derived box, GT).
  5. Oracle control: prompt SAM with the GT box itself (not the detector's
     box) -- isolates how much the mask-to-box step alone can achieve on
     this label geometry, independent of detector localization error.

All box prompts for a given image are batched into a single SAM predict()
call per variant (SAM's image encoder pass dominates cost and is
prompt-independent -- re-encoding per box would waste most of the compute).

Run ON the instance (needs `ultralytics` installed, GPU):
    python3 run_sam_refinement_ablation.py \
        --detector /workspace/models/yolov11-tenclasses.pt \
        --data-dir /workspace/leaksafe_test \
        --sam-variants mobile_sam.pt sam_b.pt sam_l.pt \
        --out /workspace/results/sam_ablation.csv
"""
import argparse
import csv
import os
import time

import numpy as np
from PIL import Image
from ultralytics import YOLO, SAM

NAMES = {
    0: 'Fentanyl_Vial_Label', 1: 'Bupivacaine_Vial_Label', 2: 'Ceftriaxone_Vial_Label',
    3: 'Paracetamol_Vial_Label', 4: 'Propofol_Vial_Label', 5: 'Cefazolin_Vial_Label',
    6: 'Suxamethonium_Vial_Label', 7: 'Dexmedetomidine_Vial_Label', 8: 'Atracurium_Vial_Label',
    9: 'Dexamethasone_Vial_Label', 10: 'Fentanyl_Syringe_Label', 11: 'Bupivacaine_Syringe_Label',
    12: 'Ceftriaxone_Syringe_Label', 13: 'Paracetamol_Syringe_Label', 14: 'Propofol_Syringe_Label',
    15: 'Cefazolin_Syringe_Label', 16: 'Suxamethonium_Syringe_Label', 17: 'Dexmedetomidine_Syringe_Label',
    18: 'Atracurium_Syringe_Label', 19: 'Dexamethasone_Syringe_Label',
}


def parse_yolo_label(label_path, W, H):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls = int(parts[0])
            cx, cy, w, h = (float(x) for x in parts[1:5])
            x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
            x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
            boxes.append((cls, x1, y1, x2, y2))
    return boxes


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_to_box(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def sam_batch_boxes(sam_model, img_path, boxes):
    """One SAM call (one image-encoder pass) for all box prompts on this
    image. Returns a list of derived (x1,y1,x2,y2) boxes, one per input
    box, aligned by index (None where SAM returned no mask), plus the
    wall-clock latency of the whole batched call in ms."""
    if not boxes:
        return [], 0.0
    t0 = time.time()
    res = sam_model.predict(img_path, bboxes=[list(b) for b in boxes], verbose=False)[0]
    latency_ms = (time.time() - t0) * 1000
    derived = []
    if res.masks is not None:
        masks = res.masks.data.cpu().numpy().astype(bool)
        for i in range(len(boxes)):
            derived.append(mask_to_box(masks[i]) if i < len(masks) else None)
    else:
        derived = [None] * len(boxes)
    return derived, latency_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--data-dir", required=True, help="dir with images/ and labels/ subfolders")
    ap.add_argument("--sam-variants", nargs="+", default=["mobile_sam.pt", "sam_b.pt", "sam_l.pt"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-nms", type=float, default=0.45)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap number of images (debug)")
    args = ap.parse_args()

    images_dir = os.path.join(args.data_dir, "images")
    labels_dir = os.path.join(args.data_dir, "labels")
    basenames = sorted(os.listdir(images_dir))
    if args.limit:
        basenames = basenames[:args.limit]
    print(f"Detector: {args.detector}")
    print(f"Images: {len(basenames)}")
    print(f"SAM variants: {args.sam_variants}")

    detector = YOLO(args.detector)
    sam_models = {v: SAM(v) for v in args.sam_variants}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fieldnames = ["basename", "cls", "class_name", "matched", "raw_iou"] + \
                 [f"sam_iou__{v}" for v in args.sam_variants] + \
                 [f"oracle_sam_iou__{v}" for v in args.sam_variants]
    rows = []
    latency_totals = {v: [] for v in args.sam_variants}  # per-image batched latency, ms

    n_gt = 0
    n_matched = 0
    for i, basename in enumerate(basenames):
        img_path = os.path.join(images_dir, basename)
        stem = basename.rsplit(".", 1)[0]
        label_path = os.path.join(labels_dir, stem + ".txt")

        im = Image.open(img_path)
        W, H = im.size
        gt_boxes = parse_yolo_label(label_path, W, H)
        if not gt_boxes:
            continue

        pred = detector.predict(img_path, conf=args.conf, iou=args.iou_nms, verbose=False)[0]
        pred_boxes = []
        if pred.boxes is not None:
            for b in pred.boxes:
                cls = int(b.cls.item())
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                pred_boxes.append((cls, x1, y1, x2, y2))

        instances = []  # (gt_cls, gt_box, matched_pred_box_or_None, raw_iou)
        for gt_cls, gx1, gy1, gx2, gy2 in gt_boxes:
            n_gt += 1
            gt_box = (gx1, gy1, gx2, gy2)
            same_cls_preds = [(p[1], p[2], p[3], p[4]) for p in pred_boxes if p[0] == gt_cls]
            best_pred, best_iou = None, 0.0
            for pb in same_cls_preds:
                iou = iou_xyxy(pb, gt_box)
                if iou > best_iou:
                    best_iou, best_pred = iou, pb
            if best_pred is not None:
                n_matched += 1
            instances.append((gt_cls, gt_box, best_pred, best_iou))

        # batch: for this image, one SAM call per variant covering both the
        # matched-prediction boxes (refinement) and the GT boxes (oracle)
        per_variant_results = {}
        for variant, sam_model in sam_models.items():
            refine_boxes = [inst[2] for inst in instances if inst[2] is not None]
            oracle_boxes = [inst[1] for inst in instances]
            all_boxes = refine_boxes + oracle_boxes
            derived, latency_ms = sam_batch_boxes(sam_model, img_path, all_boxes)
            latency_totals[variant].append(latency_ms)
            refine_derived = derived[:len(refine_boxes)]
            oracle_derived = derived[len(refine_boxes):]
            per_variant_results[variant] = (refine_derived, oracle_derived)

        refine_idx = 0
        for inst_idx, (gt_cls, gt_box, matched_pred, raw_iou) in enumerate(instances):
            row = {"basename": basename, "cls": gt_cls, "class_name": NAMES[gt_cls],
                   "matched": matched_pred is not None, "raw_iou": raw_iou}
            for variant in args.sam_variants:
                refine_derived, oracle_derived = per_variant_results[variant]
                row[f"sam_iou__{variant}"] = ""
                if matched_pred is not None:
                    d = refine_derived[refine_idx] if refine_idx < len(refine_derived) else None
                    if d is not None:
                        row[f"sam_iou__{variant}"] = iou_xyxy(d, gt_box)
                oracle_d = oracle_derived[inst_idx]
                row[f"oracle_sam_iou__{variant}"] = iou_xyxy(oracle_d, gt_box) if oracle_d is not None else ""
            if matched_pred is not None:
                refine_idx += 1
            rows.append(row)

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(basenames)} images, {n_gt} GT instances so far ({n_matched} matched)")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    latency_path = args.out.rsplit(".", 1)[0] + "_latency.csv"
    with open(latency_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sam_variant", "mean_ms_per_image_batch", "n_images"])
        for variant, vals in latency_totals.items():
            w.writerow([variant, np.mean(vals) if vals else "", len(vals)])

    print(f"\nDone. {n_gt} GT instances, {n_matched} matched by detector ({n_matched/max(1,n_gt):.1%}).")
    print(f"Results written to {args.out}")
    print(f"Per-image batched SAM latency written to {latency_path}")


if __name__ == "__main__":
    main()
