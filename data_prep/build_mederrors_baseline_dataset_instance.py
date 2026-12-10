"""Instance-side variant of build_mederrors_baseline_dataset.py -- same
rearrangement logic (MAVIS box-annotation manifests -> mederrors' two
binary-presence YOLOv5 detector datasets + two per-crop CLIP classifier
datasets), just pointed at the GCS-downloaded copies on a Vast.ai
instance's local disk instead of a local disk.

Source: /workspace/mavis_clipsafe/{train,test}/{images,labels} -- the
    CLIP-DISJOINT re-split produced by resplit_clipsafe.py, not the
    original notebook's frame-parity split (which can place temporally
    adjacent, near-duplicate frames of the same recording on both sides --
    fine for detector mAP, but a real leakage risk for the CLIP
    classifier stage where each crop is its own training example).
Output: /workspace/mederrors_baseline/{train,test}/
    detector_vial/{images,labels}/
    detector_syringe/{images,labels}/
    classifier_vial/{DrugName,...,background}/*.jpg
    classifier_syringe/{DrugName,...,background}/*.jpg

Run ON the instance:
    python3 build_mederrors_baseline_dataset_instance.py --split test
    python3 build_mederrors_baseline_dataset_instance.py --split train
"""
import argparse
import os
import random

from PIL import Image

SRC_ROOT = "/workspace/mavis_clipsafe"
DEST_ROOT = "/workspace/mederrors_baseline"

VIAL_DRUGS = {
    0: "Fentanyl", 1: "Bupivacaine", 2: "Ceftriaxone", 3: "Paracetamol", 4: "Propofol",
    5: "Cefazolin", 6: "Suxamethonium", 7: "Dexmedetomidine", 8: "Atracurium", 9: "Dexamethasone",
}
SYRINGE_DRUGS = {
    10: "Fentanyl", 11: "Bupivacaine", 12: "Ceftriaxone", 13: "Paracetamol", 14: "Propofol",
    15: "Cefazolin", 16: "Suxamethonium", 17: "Dexmedetomidine", 18: "Atracurium", 19: "Dexamethasone",
}
BACKGROUND = "background"

CROP_PAD_FRAC = 0.15
RNG_SEED = 0


def parse_yolo_label(label_path):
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


def write_detector_dataset(basenames_boxes, images_src, dest_dir, class_indices, label):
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
    rng = random.Random(RNG_SEED)
    for drug in list(drug_map.values()) + [BACKGROUND]:
        os.makedirs(os.path.join(dest_dir, drug), exist_ok=True)

    n_crops = {d: 0 for d in drug_map.values()}
    background_candidates = []

    for basename, boxes in basenames_boxes.items():
        rel_boxes = [b for b in boxes if b[0] in class_indices]
        if not rel_boxes:
            if not any(b[0] in other_class_indices for b in boxes):
                background_candidates.append(basename)
            continue
        img_path = os.path.join(images_src, basename)
        try:
            im = Image.open(img_path)
            im.load()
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
            crop = im.crop((x1, y1, x2, y2)).convert("RGB")
            crop.save(os.path.join(dest_dir, drug, f"{stem}_{i}.jpg"), quality=90)
            n_crops[drug] += 1
        im.close()

    target_bg = max(1, int(sum(n_crops.values()) / max(1, len(drug_map))))
    rng.shuffle(background_candidates)
    n_bg = 0
    for basename in background_candidates:
        if n_bg >= target_bg:
            break
        img_path = os.path.join(images_src, basename)
        try:
            im = Image.open(img_path)
            im.load()
        except Exception:
            continue
        W, H = im.size
        crop_w, crop_h = int(W * rng.uniform(0.06, 0.18)), int(H * rng.uniform(0.06, 0.18))
        if crop_w < 10 or crop_h < 10:
            im.close()
            continue
        x1 = rng.randint(0, max(0, W - crop_w))
        y1 = rng.randint(0, max(0, H - crop_h))
        crop = im.crop((x1, y1, x1 + crop_w, y1 + crop_h)).convert("RGB")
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

    images_src = os.path.join(SRC_ROOT, args.split, "images")
    labels_src = os.path.join(SRC_ROOT, args.split, "labels")
    dest = os.path.join(DEST_ROOT, args.split)

    basenames_boxes = {}
    for fname in sorted(os.listdir(images_src)):
        stem = fname.rsplit(".", 1)[0]
        label_path = os.path.join(labels_src, stem + ".txt")
        basenames_boxes[fname] = parse_yolo_label(label_path)

    print(f"Split: {args.split} ({len(basenames_boxes)} images)")

    vial_idx = set(VIAL_DRUGS.keys())
    syringe_idx = set(SYRINGE_DRUGS.keys())

    write_detector_dataset(basenames_boxes, images_src, os.path.join(dest, "detector_vial"), vial_idx, "vial")
    write_detector_dataset(basenames_boxes, images_src, os.path.join(dest, "detector_syringe"), syringe_idx, "syringe")

    write_classifier_dataset(basenames_boxes, images_src, os.path.join(dest, "classifier_vial"),
                              vial_idx, VIAL_DRUGS, syringe_idx, "vial")
    write_classifier_dataset(basenames_boxes, images_src, os.path.join(dest, "classifier_syringe"),
                              syringe_idx, SYRINGE_DRUGS, vial_idx, "syringe")

    print(f"\nDone. Output under {dest}/")


if __name__ == "__main__":
    main()
