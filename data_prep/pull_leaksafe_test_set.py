"""Reconstruct exactly which images belong to the leak-safe test split
(from the already-decided clip_assignment.json produced by
resplit_clipsafe.py earlier), then bucket-to-local copy just those images
plus their original 20-class MAVIS labels -- for the SAM box-refinement
ablation, which only needs the test set (SAM is used frozen, no training).

Source images/labels can live in EITHER gs://YOUR_BUCKET_NAME/
MAVIS_reconstructed_dataset/train/ or .../test/ (the clip-safe split is a
different partition than the original train/test split those folders
were named for), so both are checked.

Run ON the instance:
    python3 pull_leaksafe_test_set.py
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resplit_clipsafe import build_clip_ids, split_special_clip, SPECIAL_CLIP

BUCKET_ROOT = "gs://YOUR_BUCKET_NAME/MAVIS_reconstructed_dataset"
DEST = "/workspace/leaksafe_test"
CLIP_ASSIGNMENT = "/workspace/clip_assignment.json"
LISTING_CACHE = "/workspace/bucket_listings.json"


def gsutil_ls(path):
    out = subprocess.run(["gsutil", "ls", path], capture_output=True, text=True)
    return [os.path.basename(l.strip()) for l in out.stdout.splitlines() if l.strip()]


def main():
    with open(CLIP_ASSIGNMENT) as f:
        assignment = json.load(f)
    test_clips = set(assignment["test_clips"])

    if os.path.exists(LISTING_CACHE):
        with open(LISTING_CACHE) as f:
            listings = json.load(f)
    else:
        print("Listing bucket images (both original splits)...")
        listings = {
            "train_images": gsutil_ls(f"{BUCKET_ROOT}/train/images/"),
            "test_images": gsutil_ls(f"{BUCKET_ROOT}/test/images/"),
        }
        with open(LISTING_CACHE, "w") as f:
            json.dump(listings, f)

    all_basenames = list(set(listings["train_images"]) | set(listings["test_images"]))
    print(f"Total pooled basenames: {len(all_basenames)}")

    clip_id = build_clip_ids(all_basenames)
    test_basenames = [b for b, cid in clip_id.items() if cid in test_clips]

    # SPECIAL_CLIP (GH_GH012697) is excluded from the whole-clip test_clips
    # list entirely -- it got its own internal buffered split in
    # resplit_clipsafe.py's main(), so its test-side contribution has to be
    # recomputed the same way here rather than looked up in clip_assignment.json.
    special_basenames = [b for b, cid in clip_id.items() if cid == SPECIAL_CLIP]
    if special_basenames:
        train_frac = assignment.get("train_frac_requested", 0.8)
        _, special_test = split_special_clip(special_basenames, train_frac)
        print(f"Special clip {SPECIAL_CLIP}: {len(special_test)} test images recovered "
              f"(missing from clip_assignment.json's test_clips list)")
        test_basenames.extend(special_test)

    print(f"Leak-safe test set: {len(test_basenames)} images (expected 2978)")

    # figure out which original split each basename actually lives under
    train_set = set(listings["train_images"])
    test_set = set(listings["test_images"])

    os.makedirs(f"{DEST}/images", exist_ok=True)
    os.makedirs(f"{DEST}/labels", exist_ok=True)

    from_train, from_test, missing = [], [], []
    for b in test_basenames:
        if b in test_set:
            from_test.append(b)
        elif b in train_set:
            from_train.append(b)
        else:
            missing.append(b)
    print(f"  from original test/: {len(from_test)}, from original train/: {len(from_train)}, missing: {len(missing)}")
    if missing:
        print(f"  MISSING (first 10): {missing[:10]}")

    def cp_batch(basenames, src_split, label):
        if not basenames:
            return
        CHUNK = 200
        for i in range(0, len(basenames), CHUNK):
            chunk = basenames[i:i + CHUNK]
            img_srcs = [f"{BUCKET_ROOT}/{src_split}/images/{b}" for b in chunk]
            subprocess.run(["gsutil", "-m", "-q", "cp"] + img_srcs + [f"{DEST}/images/"], check=False)
            label_srcs = [f"{BUCKET_ROOT}/{src_split}/labels/{b.rsplit('.', 1)[0]}.txt" for b in chunk]
            subprocess.run(["gsutil", "-m", "-q", "cp"] + label_srcs + [f"{DEST}/labels/"], check=False)
            print(f"  [{label}] {min(i + CHUNK, len(basenames))}/{len(basenames)}")

    cp_batch(from_test, "test", "from-test")
    cp_batch(from_train, "train", "from-train")

    n_images = len(os.listdir(f"{DEST}/images"))
    n_labels = len(os.listdir(f"{DEST}/labels"))
    print(f"\nDone. {n_images} images, {n_labels} labels in {DEST}/")


if __name__ == "__main__":
    main()
