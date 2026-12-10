"""Assemble the reconstructed TRAINING set into a single YOLO-format
dataset folder, copying already-local images from the local data
archive where possible and only downloading the (small) remainder from
the private GCS bucket (contact the corresponding author for access).

Sibling to assemble_test_set.py -- same logic, but for the i%2==0 half of
the notebook's split (train_split_manifest.json) rather than the held-out
half, saved to a separate destination folder so train/test never mix.

Run locally (not on the Pi):
    python3 assemble_train_set.py
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = "./data/MAVIS_reconstructed_train_set"
DEST_IMAGES = os.path.join(DEST, "images")
DEST_LABELS = os.path.join(DEST, "labels")

SSD_INDEX_PATH = ("/private/tmp/claude-501/-Users-solomonnsumba-Desktop-AirQount-Working-folder-2026-"
                   "police-data-annotations/b7ab41ae-1242-411a-bd43-37bc576841df/scratchpad/mavis_dataset/"
                   "ssd_all_images.txt")

NAMES = {
    0: 'Fentanyl_Vial_Label', 1: 'Bupivacaine_Vial_Label', 2: 'Ceftriaxone_Vial_Label',
    3: 'Paracetamol_Vial_Label', 4: 'Propofol_Vial_Label', 5: 'Cefazolin_Vial_Label',
    6: 'Suxamethonium_Vial_Label', 7: 'Dexmedetomidine_Vial_Label', 8: 'Atracurium_Vial_Label',
    9: 'Dexamethasone_Vial_Label', 10: 'Fentanyl_Syringe_Label', 11: 'Bupivacaine_Syringe_Label',
    12: 'Ceftriaxone_Syringe_Label', 13: 'Paracetamol_Syringe_Label', 14: 'Propofol_Syringe_Label',
    15: 'Cefazolin_Syringe_Label', 16: 'Suxamethonium_Syringe_Label', 17: 'Dexmedetomidine_Syringe_Label',
    18: 'Atracurium_Syringe_Label', 19: 'Dexamethasone_Syringe_Label',
}


def main():
    os.makedirs(DEST_IMAGES, exist_ok=True)
    os.makedirs(DEST_LABELS, exist_ok=True)

    with open(os.path.join(HERE, "train_split_manifest.json")) as f:
        manifest = json.load(f)

    with open(SSD_INDEX_PATH) as f:
        ssd_paths = [l.strip() for l in f if l.strip()]
    from collections import defaultdict
    basename_map = defaultdict(list)
    for p in ssd_paths:
        basename_map[os.path.basename(p).lower()].append(p)

    copied_local = 0
    to_download = []

    for v in manifest:
        basename = v["basename"]
        dest_img = os.path.join(DEST_IMAGES, basename)
        dest_label = os.path.join(DEST_LABELS, basename.rsplit('.', 1)[0] + '.txt')

        # always (re)write the label file -- cheap, and label content comes
        # from the manifest regardless of where the image itself lives
        with open(dest_label, "w") as lf:
            lf.write('\n'.join(v["label_lines"]))
            if v["label_lines"]:
                lf.write('\n')

        if os.path.exists(dest_img):
            continue  # already assembled from a previous run

        key = basename.lower()
        if key in basename_map:
            src = basename_map[key][0]
            shutil.copy2(src, dest_img)
            copied_local += 1
        else:
            to_download.append(v)

    print(f"Copied from local SSD: {copied_local}")
    print(f"Need to download from GCS: {len(to_download)}")

    if to_download:
        manifest_path = os.path.join(HERE, "train_split_missing.json")
        with open(manifest_path, "w") as f:
            json.dump(to_download, f, indent=2)

        gcs_list_path = os.path.join(HERE, "gcs_download_list_train.txt")
        with open(gcs_list_path, "w") as f:
            for v in to_download:
                f.write(v["bucket_path"] + "\n")
        print(f"GCS download list written to {gcs_list_path} ({len(to_download)} paths)")
        print(f"Run: cat '{gcs_list_path}' | gsutil -o \"GSUtil:parallel_process_count=1\" -m cp -I '{DEST_IMAGES}/'")

    # write data.yaml (train points at this folder's own images; val left
    # pointing at the sibling reconstructed test set for convenience)
    data_yaml_path = os.path.join(DEST, "data.yaml")
    with open(data_yaml_path, "w") as f:
        f.write(f"path: {DEST}\n")
        f.write("train: images\n")
        f.write("val: ../MAVIS_reconstructed_test_set/images\n")
        f.write(f"nc: {len(NAMES)}\n")
        f.write("names:\n")
        for k, v in NAMES.items():
            f.write(f"  {k}: {v}\n")
    print(f"data.yaml written to {data_yaml_path}")

    n_images_present = len([f for f in os.listdir(DEST_IMAGES)])
    print(f"\nImages currently in {DEST_IMAGES}: {n_images_present}")


if __name__ == "__main__":
    main()
