"""Mirror the reconstructed test/train sets into a single consolidated
GCS folder, efficiently: for any image that already exists in the bucket
under its original cleaned_data_{batch}_download/ path, do a
bucket-to-bucket copy (no round-trip through this machine); only upload
directly from local disk for images that genuinely don't exist in the
bucket at all. Labels always upload from local disk (they never existed
in the bucket under any original path -- they're a product of this
project's remapping, not the original CVAT export).

Destination: gs://YOUR_BUCKET_NAME/MAVIS_reconstructed_dataset/{split}/

Run locally:
    python3 upload_reconstructed_dataset_to_bucket.py --split test
    python3 upload_reconstructed_dataset_to_bucket.py --split train
"""
import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
LISTING_DIR = ("/private/tmp/claude-501/-Users-solomonnsumba-Desktop-AirQount-Working-folder-2026-"
               "police-data-annotations/b7ab41ae-1242-411a-bd43-37bc576841df/scratchpad/mavis_dataset/listings")
BUCKET_ROOT = "gs://YOUR_BUCKET_NAME/MAVIS_reconstructed_dataset"

SPLIT_CONFIG = {
    "test": {
        "manifest": "test_split_manifest.json",
        "local_dir": "./data/MAVIS_reconstructed_test_set",
        "bucket_prefix": f"{BUCKET_ROOT}/test",
    },
    "train": {
        "manifest": "train_split_manifest.json",
        "local_dir": "./data/MAVIS_reconstructed_train_set",
        "bucket_prefix": f"{BUCKET_ROOT}/train",
    },
}

BATCHES = ["first", "second", "third", "fourth", "fifth"]


def gsutil_cp_batch(sources, dest, label):
    """Run gsutil cp over a list of sources in chunks, quoting each
    argument individually (spaces-in-filenames bug bit us twice already)
    and with multiprocessing disabled (macOS -m hangs)."""
    if not sources:
        return
    CHUNK = 200
    total = len(sources)
    for i in range(0, total, CHUNK):
        chunk = sources[i:i + CHUNK]
        cmd = ["gsutil", "-o", "GSUtil:parallel_process_count=1", "-q", "cp"] + chunk + [dest]
        subprocess.run(cmd, check=False)
        print(f"  [{label}] {min(i + CHUNK, total)}/{total}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "train"], required=True)
    args = ap.parse_args()
    cfg = SPLIT_CONFIG[args.split]

    with open(os.path.join(HERE, cfg["manifest"])) as f:
        manifest = json.load(f)

    # load fresh per-batch bucket listings (basename -> present in bucket)
    bucket_basenames = set()
    for batch in BATCHES:
        listing_file = os.path.join(LISTING_DIR, f"{batch}_listing.txt")
        with open(listing_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    bucket_basenames.add(os.path.basename(line))

    already_in_bucket = []   # (bucket_path, basename) -- bucket-to-bucket copy
    needs_local_upload = []  # basename -- upload from local disk

    for v in manifest:
        if v["basename"] in bucket_basenames:
            already_in_bucket.append(v["bucket_path"])
        else:
            needs_local_upload.append(v["basename"])

    print(f"Split: {args.split} ({len(manifest)} total images)")
    print(f"  Already in bucket (bucket-to-bucket copy): {len(already_in_bucket)}")
    print(f"  Not in bucket (local upload needed): {len(needs_local_upload)}")

    images_dest = f"{cfg['bucket_prefix']}/images/"
    labels_dest = f"{cfg['bucket_prefix']}/labels/"

    # 1. bucket-to-bucket copy for images already present in the original locations
    gsutil_cp_batch(already_in_bucket, images_dest, "bucket-to-bucket")

    # 2. direct local upload for the rest
    local_images_dir = os.path.join(cfg["local_dir"], "images")
    local_paths = [os.path.join(local_images_dir, b) for b in needs_local_upload]
    gsutil_cp_batch(local_paths, images_dest, "local-upload (images)")

    # 3. labels always come from local disk
    local_labels_dir = os.path.join(cfg["local_dir"], "labels")
    label_paths = [os.path.join(local_labels_dir, f) for f in os.listdir(local_labels_dir)]
    gsutil_cp_batch(label_paths, labels_dest, "local-upload (labels)")

    # 4. data.yaml too, for completeness
    data_yaml = os.path.join(cfg["local_dir"], "data.yaml")
    if os.path.exists(data_yaml):
        subprocess.run(["gsutil", "-q", "cp", data_yaml, f"{cfg['bucket_prefix']}/data.yaml"], check=False)

    print(f"\nDone. Destination: {cfg['bucket_prefix']}/")


if __name__ == "__main__":
    main()
