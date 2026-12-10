"""Cheap search over resplit_clipsafe.py's tie-break RNG seed to find a
clip-disjoint train/test assignment where every one of the 20 label
classes (10 drugs x {vial,syringe}) has at least MIN_TEST_BOXES instances
on the test side -- without actually building crops each time (just
parses label files for candidate test-side images).

Run ON the instance, after resplit_clipsafe.py's SRC_ROOT pooling logic
is available (this reimplements the same clip-id + pooling, but only
counts boxes per class instead of writing any files):
    python3 search_clipsafe_seed.py --train-frac 0.8 --min-test-boxes 3 --n-seeds 30
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resplit_clipsafe import SRC_ROOT, build_clip_ids, greedy_assign
from collections import defaultdict

VIAL_DRUGS = {0: "Fentanyl", 1: "Bupivacaine", 2: "Ceftriaxone", 3: "Paracetamol", 4: "Propofol",
              5: "Cefazolin", 6: "Suxamethonium", 7: "Dexmedetomidine", 8: "Atracurium", 9: "Dexamethasone"}
SYRINGE_DRUGS = {10: "Fentanyl", 11: "Bupivacaine", 12: "Ceftriaxone", 13: "Paracetamol", 14: "Propofol",
                  15: "Cefazolin", 16: "Suxamethonium", 17: "Dexmedetomidine", 18: "Atracurium", 19: "Dexamethasone"}


def parse_label_counts(label_path):
    counts = defaultdict(int)
    if not os.path.exists(label_path):
        return counts
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                counts[int(parts[0])] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--min-test-boxes", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=30)
    args = ap.parse_args()

    pool = {}
    for split in ["test", "train"]:
        images_dir = os.path.join(SRC_ROOT, split, "images")
        labels_dir = os.path.join(SRC_ROOT, split, "labels")
        for fname in os.listdir(images_dir):
            stem = fname.rsplit(".", 1)[0]
            label_path = os.path.join(labels_dir, stem + ".txt")
            pool[fname] = label_path if os.path.exists(label_path) else None

    clip_id = build_clip_ids(list(pool.keys()))
    clip_to_basenames = defaultdict(list)
    for b, cid in clip_id.items():
        clip_to_basenames[cid].append(b)
    sizes = {cid: len(names) for cid, names in clip_to_basenames.items()}

    print(f"Caching per-image class counts ({len(pool)} label files)...")
    per_image_counts = {}
    for b, label_path in pool.items():
        per_image_counts[b] = parse_label_counts(label_path)

    best = None
    for seed in range(args.n_seeds):
        train_clips, test_clips = greedy_assign(sizes, args.train_frac, seed=seed)
        test_basenames = [b for cid in test_clips for b in clip_to_basenames[cid]]

        test_class_counts = defaultdict(int)
        for b in test_basenames:
            for cls, n in per_image_counts[b].items():
                test_class_counts[cls] += n

        all_classes = list(VIAL_DRUGS.keys()) + list(SYRINGE_DRUGS.keys())
        min_count = min(test_class_counts.get(c, 0) for c in all_classes)
        n_below = sum(1 for c in all_classes if test_class_counts.get(c, 0) < args.min_test_boxes)
        train_frac_actual = 1 - len(test_basenames) / len(pool)

        print(f"seed={seed:2d}  train_frac={train_frac_actual:.3f}  "
              f"min_class_count={min_count:3d}  classes_below_thresh={n_below:2d}")

        score = (n_below, -min_count, abs(train_frac_actual - args.train_frac))
        if best is None or score < best[0]:
            best = (score, seed, train_frac_actual, min_count, n_below)

    print(f"\nBest seed: {best[1]} (train_frac={best[2]:.3f}, min_class_count={best[3]}, "
          f"classes_below_thresh={best[4]})")


if __name__ == "__main__":
    main()
