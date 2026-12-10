"""Rearrange the already-reconstructed MAVIS train/test sets into the
format expected by the chan2024 (mederrors) two-stage pipeline, so that
architecture can be retrained FROM SCRATCH on MAVIS's own data and taxonomy
-- a controlled "phase-one pipeline on phase-two dataset" baseline that
isolates architectural effects from environmental ones.

We do NOT use mederrors' pretrained weights: their vocabulary (21 vial /
22 syringe drug names) only overlaps 5 of MAVIS's 10 drugs (Fentanyl,
Cefazolin, Propofol, Dexamethasone, Suxamethonium/Succinylcholine), so
running their weights out-of-domain would confound "wrong vocabulary"
with "wrong architecture." Retraining their exact two-stage design on
MAVIS's data keeps the comparison to architecture alone.

mederrors' pipeline needs two different data shapes per object type
(vial / syringe), built from the SAME reconstructed manifests already
used for the single-stage MAVIS models:

  1. Detector (YOLOv5 format): binary presence only -- "is there a
     {vial,syringe} drug label in this crop-region of the frame" --
     single class 0, boxes collapsed across all 10 drugs.
  2. Classifier (ImageFolder format, for CLIP ViT-L/14 linear-probe
     fine-tuning): crop out each ground-truth box and label the crop by
     drug identity (10 classes) plus an 11th "background" class of
     non-label crops, mirroring mederrors' own background-rejection
     class in classify.py.

Source: the assembled reconstructed sets already on the SSD
    ./data/MAVIS_reconstructed_{train,test}_set/{images,labels}
Output:
    ./data/MAVIS_mederrors_baseline/{train,test}/
        detector_vial/{images,labels}/
        detector_syringe/{images,labels}/
        classifier_vial/{DrugName,...,background}/*.jpg
        classifier_syringe/{DrugName,...,background}/*.jpg

Run locally (no GPU needed -- pure CPU/disk work):
    python3 build_mederrors_baseline_dataset.py --split test
    python3 build_mederrors_baseline_dataset.py --split train
"""
import argparse
import os
import random

from PIL import Image

SRC_ROOT = "./data"
DEST_ROOT = "./data/MAVIS_mederrors_baseline"

SPLIT_SRC = {
    "test": os.path.join(SRC_ROOT, "MAVIS_reconstructed_test_set"),
    "train": os.path.join(SRC_ROOT, "MAVIS_reconstructed_train_set"),
}

# index -> base drug name, split by object type (matches reconstruct_test_split.py's NAMES)
VIAL_DRUGS = {
    0: "Fentanyl", 1: "Bupivacaine", 2: "Ceftriaxone", 3: "Paracetamol", 4: "Propofol",
    5: "Cefazolin", 6: "Suxamethonium", 7: "Dexmedetomidine", 8: "Atracurium", 9: "Dexamethasone",
}
SYRINGE_DRUGS = {
    10: "Fentanyl", 11: "Bupivacaine", 12: "Ceftriaxone", 13: "Paracetamol", 14: "Propofol",
    15: "Cefazolin", 16: "Suxamethonium", 17: "Dexmedetomidine", 18: "Atracurium", 19: "Dexamethasone",
}
BACKGROUND = "background"

CROP_PAD_FRAC = 0.15  # pad each box by this fraction of its own size before cropping, for context
RNG_SEED = 0


def parse_yolo_label(label_path):
    """Returns list of (cls, cx, cy, w, h), all normalized floats."""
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
            boxes.append((cls, cx, cy, w, h))
    return boxes


def box_to_pixels(cx, cy, w, h, W, H, pad_frac=0.0):
    bw, bh = w * W, h * H
    bw *= (1 + pad_frac)
    bh *= (1 + pad_frac)
    x1 = max(0, cx * W - bw / 2)
    y1 = max(0, cy * H - bh / 2)
    x2 = min(W, cx * W + bw / 2)
    y2 = min(H, cy * H + bh / 2)
    return int(x1), int(y1), int(x2), int(y2)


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


def write_detector_dataset(basenames_boxes, images_src, dest_dir, class_indices, drug_map, label):
    """class_indices: the set of label-index values belonging to this object type
    (used to select which boxes count as positives); all get collapsed to class 0."""
    images_dir = os.path.join(dest_dir, "images")
    labels_dir = os.path.join(dest_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    n_positive_images = 0
    n_boxes = 0
    for basename, boxes in basenames_boxes.items():
        stem = basename.rsplit(".", 1)[0]
        rel_boxes = [b for b in boxes if b[0] in class_indices]
        img_dest = os.path.join(images_dir, basename)
        if not os.path.exists(img_dest):
            os.symlink(os.path.join(images_src, basename), img_dest)
        label_dest = os.path.join(labels_dir, stem + ".txt")
        with open(label_dest, "w") as f:
            for cls, cx, cy, w, h in rel_boxes:
                f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        if rel_boxes:
            n_positive_images += 1
            n_boxes += len(rel_boxes)

    print(f"  [{label}] detector dataset: {len(basenames_boxes)} images "
          f"({n_positive_images} with >=1 box, {n_boxes} boxes total) -> {dest_dir}")


def write_classifier_dataset(basenames_boxes, images_src, dest_dir, class_indices, drug_map, other_class_indices, label):
    """Crop each ground-truth box of this object type into
    dest_dir/{DrugName}/*.jpg, plus a background/ class of random non-label
    crops sampled from images that contain NO box of this object type
    (checked against boxes of the OTHER object type too via IoU, so a
    syringe-classifier background crop can't accidentally straddle a real
    vial box in the same frame, and vice versa)."""
    rng = random.Random(RNG_SEED)
    for drug in list(drug_map.values()) + [BACKGROUND]:
        os.makedirs(os.path.join(dest_dir, drug), exist_ok=True)

    n_crops = {d: 0 for d in drug_map.values()}
    background_candidates = []  # (basename, all_boxes) for images with zero boxes of this type

    for basename, boxes in basenames_boxes.items():
        rel_boxes = [b for b in boxes if b[0] in class_indices]
        if not rel_boxes:
            if not any(b[0] in other_class_indices for b in boxes):
                background_candidates.append(basename)  # totally clean frame, safest background source
            continue
        img_path = os.path.join(images_src, basename)
        try:
            im = Image.open(img_path)
        except Exception as e:
            print(f"    skip {basename}: {e}")
            continue
        W, H = im.size
        stem = basename.rsplit(".", 1)[0]
        for i, (cls, cx, cy, w, h) in enumerate(rel_boxes):
            drug = drug_map[cls]
            x1, y1, x2, y2 = box_to_pixels(cx, cy, w, h, W, H, pad_frac=CROP_PAD_FRAC)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = im.crop((x1, y1, x2, y2))
            crop.save(os.path.join(dest_dir, drug, f"{stem}_{i}.jpg"), quality=90)
            n_crops[drug] += 1
        im.close()

    # background: sample enough clean-frame random crops to roughly match the
    # average per-drug crop count (keeps the 11-way classifier reasonably balanced)
    target_bg = max(1, int(sum(n_crops.values()) / max(1, len(drug_map))))
    rng.shuffle(background_candidates)
    n_bg = 0
    for basename in background_candidates:
        if n_bg >= target_bg:
            break
        img_path = os.path.join(images_src, basename)
        try:
            im = Image.open(img_path)
        except Exception:
            continue
        W, H = im.size
        crop_w, crop_h = int(W * rng.uniform(0.06, 0.18)), int(H * rng.uniform(0.06, 0.18))
        if crop_w < 10 or crop_h < 10:
            im.close()
            continue
        x1 = rng.randint(0, max(0, W - crop_w))
        y1 = rng.randint(0, max(0, H - crop_h))
        crop = im.crop((x1, y1, x1 + crop_w, y1 + crop_h))
        stem = basename.rsplit(".", 1)[0]
        crop.save(os.path.join(dest_dir, BACKGROUND, f"{stem}_bg.jpg"), quality=90)
        im.close()
        n_bg += 1

    print(f"  [{label}] classifier dataset -> {dest_dir}")
    for drug, n in n_crops.items():
        print(f"    {drug}: {n} crops")
    print(f"    {BACKGROUND}: {n_bg} crops (from {len(background_candidates)} clean-frame candidates)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train"], required=True)
    args = ap.parse_args()

    src = SPLIT_SRC[args.split]
    images_src = os.path.join(src, "images")
    labels_src = os.path.join(src, "labels")
    dest = os.path.join(DEST_ROOT, args.split)

    basenames_boxes = {}
    for fname in sorted(os.listdir(images_src)):
        stem = fname.rsplit(".", 1)[0]
        label_path = os.path.join(labels_src, stem + ".txt")
        basenames_boxes[fname] = parse_yolo_label(label_path)

    print(f"Split: {args.split} ({len(basenames_boxes)} images)")

    vial_idx = set(VIAL_DRUGS.keys())
    syringe_idx = set(SYRINGE_DRUGS.keys())

    write_detector_dataset(basenames_boxes, images_src, os.path.join(dest, "detector_vial"),
                            vial_idx, VIAL_DRUGS, "vial")
    write_detector_dataset(basenames_boxes, images_src, os.path.join(dest, "detector_syringe"),
                            syringe_idx, SYRINGE_DRUGS, "syringe")

    write_classifier_dataset(basenames_boxes, images_src, os.path.join(dest, "classifier_vial"),
                              vial_idx, VIAL_DRUGS, syringe_idx, "vial")
    write_classifier_dataset(basenames_boxes, images_src, os.path.join(dest, "classifier_syringe"),
                              syringe_idx, SYRINGE_DRUGS, vial_idx, "syringe")

    print(f"\nDone. Output under {dest}/")


if __name__ == "__main__":
    main()
