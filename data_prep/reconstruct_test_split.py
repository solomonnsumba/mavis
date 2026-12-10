"""Reconstruct the exact train/val (test) split used by the original
training notebook (YOLOandRTDETR_tenclasses.ipynb), so we can evaluate
mAP/precision/recall on the real held-out test set (and, separately,
reproduce the real training set) without needing a fresh CoRSU
data-release approval -- the data already lives in the
the private GCS bucket the notebook itself downloaded from (contact the corresponding author for access).

Reproduces, per download batch, the notebook's exact logic:
    for i, name in enumerate(train.txt lines):
        if image exists and label exists:
            i even -> train, i odd -> val

Then applies the notebook's class remapping (cell 64) to each label
file, dropping any class not in the 20-class ten-drug taxonomy (exactly
as the notebook did in-place on labels/train/ and labels/val/).

Output: two manifests (JSON) of exactly which (bucket_path,
local_label_text) pairs constitute the reconstructed test set and the
reconstructed training set, plus size estimates, WITHOUT downloading any
images yet -- that's a separate, deliberate step given how large the
source folders are (55GB across all 5 batches).
"""
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ANNOT_DIR = "/private/tmp/claude-501/-Users-solomonnsumba-Desktop-AirQount-Working-folder-2026-police-data-annotations/b7ab41ae-1242-411a-bd43-37bc576841df/scratchpad/mavis_dataset/annotations"
LISTING_DIR = "/private/tmp/claude-501/-Users-solomonnsumba-Desktop-AirQount-Working-folder-2026-police-data-annotations/b7ab41ae-1242-411a-bd43-37bc576841df/scratchpad/mavis_dataset/listings"

BATCHES = ["first", "second", "third", "fourth", "fifth"]

# from notebook cell 64: old 50-class index (str) -> new 20-class index (str)
CLASS_REMAP = {
    '2': '0', '13': '1', '18': '2', '9': '3', '8': '4', '4': '5', '7': '6',
    '15': '7', '6': '8', '10': '9', '20': '10', '30': '11', '35': '12',
    '26': '13', '25': '14', '21': '15', '24': '16', '32': '17', '23': '18', '27': '19',
}

NAMES = {
    0: 'Fentanyl_Vial_Label', 1: 'Bupivacaine_Vial_Label', 2: 'Ceftriaxone_Vial_Label',
    3: 'Paracetamol_Vial_Label', 4: 'Propofol_Vial_Label', 5: 'Cefazolin_Vial_Label',
    6: 'Suxamethonium_Vial_Label', 7: 'Dexmedetomidine_Vial_Label', 8: 'Atracurium_Vial_Label',
    9: 'Dexamethasone_Vial_Label', 10: 'Fentanyl_Syringe_Label', 11: 'Bupivacaine_Syringe_Label',
    12: 'Ceftriaxone_Syringe_Label', 13: 'Paracetamol_Syringe_Label', 14: 'Propofol_Syringe_Label',
    15: 'Cefazolin_Syringe_Label', 16: 'Suxamethonium_Syringe_Label', 17: 'Dexmedetomidine_Syringe_Label',
    18: 'Atracurium_Syringe_Label', 19: 'Dexamethasone_Syringe_Label',
}


def remap_label_lines(lines):
    new_lines = []
    for line in lines:
        parts = line.strip().split(' ')
        if not parts or parts[0] == '':
            continue
        old_cls = parts[0]
        if old_cls in CLASS_REMAP:
            parts[0] = CLASS_REMAP[old_cls]
            new_lines.append(' '.join(parts))
        # else: dropped, exactly as the notebook's `if first_word in my_dict` did
    return new_lines


def main():
    val_manifest = []    # list of dicts: {bucket_path, basename, batch, label_lines (remapped)}
    train_manifest = []  # same shape, for the i%2==0 (train) side of the split

    for batch in BATCHES:
        train_txt = os.path.join(ANNOT_DIR, f"{batch}_download_annotations", "train.txt")
        labels_dir = os.path.join(ANNOT_DIR, f"{batch}_download_annotations", "labels", "train",
                                   f"cleaned_data_{batch}_download")
        listing_file = os.path.join(LISTING_DIR, f"{batch}_listing.txt")

        with open(train_txt) as f:
            image_lines = [l.strip() for l in f.readlines() if l.strip()]

        with open(listing_file) as f:
            existing_images = set(os.path.basename(l.strip()) for l in f.readlines() if l.strip())

        existing_labels = set(os.listdir(labels_dir)) if os.path.isdir(labels_dir) else set()

        batch_val = 0
        batch_train = 0
        for i, line in enumerate(image_lines):
            img_basename = line.split('/')[-1]
            txt_basename = img_basename.rsplit('.', 1)[0] + '.txt'

            if img_basename in existing_images and txt_basename in existing_labels:
                label_path = os.path.join(labels_dir, txt_basename)
                with open(label_path) as lf:
                    raw_lines = lf.readlines()
                remapped = remap_label_lines(raw_lines)
                entry = {
                    "batch": batch,
                    "basename": img_basename,
                    "bucket_path": f"gs://YOUR_BUCKET_NAME/cleaned_data_{batch}_download/{img_basename}",
                    "label_lines": remapped,
                    "n_instances": len(remapped),
                }
                if i % 2 == 0:
                    batch_train += 1
                    train_manifest.append(entry)
                else:
                    batch_val += 1
                    val_manifest.append(entry)
        print(f"{batch}: train={batch_train} val={batch_val} (of {len(image_lines)} listed)")

    print(f"\nTotal reconstructed: train={len(train_manifest)}, val(test)={len(val_manifest)}")
    for name, manifest in [("val(test)", val_manifest), ("train", train_manifest)]:
        n_with_instances = sum(1 for v in manifest if v["n_instances"] > 0)
        total_instances = sum(v["n_instances"] for v in manifest)
        print(f"{name}: images with >=1 of the 20 target-class instances: "
              f"{n_with_instances}/{len(manifest)}; total instances: {total_instances}")

    val_out = os.path.join(HERE, "test_split_manifest.json")
    with open(val_out, "w") as f:
        json.dump(val_manifest, f, indent=2)
    print(f"\nVal(test) manifest saved to {val_out}")

    train_out = os.path.join(HERE, "train_split_manifest.json")
    with open(train_out, "w") as f:
        json.dump(train_manifest, f, indent=2)
    print(f"Train manifest saved to {train_out}")


if __name__ == "__main__":
    main()
