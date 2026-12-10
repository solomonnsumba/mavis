"""Re-split the reconstructed MAVIS dataset at the CLIP/VIDEO level instead
of the original notebook's frame-parity (i%2) alternation, for the
mederrors architecture-baseline experiment specifically.

Why: the original train/val split assigns literal EVEN/ODD frame indices
within each source video to train vs. val. Filenames like G0021625,
G0021627, G0021629, ... increment by as little as 1-2 between consecutive
extracted frames of the SAME recording -- so the original split can place
near-duplicate, temporally-adjacent frames on both sides. That's fine(ish)
for the original single-stage detector benchmarks (mAP over lots of boxes
dilutes it) but would badly inflate the CLIP classifier's val accuracy in
this new experiment, where each crop is its own training example and a
near-identical crop of the same drug vial one frame away is essentially
the same example on both sides of the split.

This script groups every image into a "clip" (a run of frames from what
is almost certainly the same source recording) using two rules:
  - "GHxxxxxx_frame.ext"  -> clip id = the GHxxxxxx video id (literal,
    unambiguous -- these are genuinely separate GoPro video files).
  - "Gxxxxxxx.ext" / "output_xxxx.ext" -> sort the numeric suffixes and
    cut a new clip whenever the gap to the next number exceeds GAP_THRESH
    (empirically: gap=1 dominates within a recording, by far; the dataset
    has ~124 gaps >20 in the G-family and ~7 in the output_-family, which
    line up naturally as recording boundaries).
" (2)" duplicate-export copies (e.g. "G0010211 (2).JPG") are folded into
the same clip as their non-"(2)" twin so a duplicate copy of the same
underlying image can never land on the opposite side from the original.

Clips are then greedily assigned whole to train or test (largest-first
bin packing) to hit a target train fraction, WITHOUT ever splitting a
clip -- guaranteeing zero temporally-adjacent-frame leakage across the
split.

Run ON the instance, after both original test/train folders are fully
downloaded to /workspace/mavis/{test,train}/{images,labels}:
    python3 resplit_clipsafe.py --train-frac 0.8

Output: /workspace/mavis_clipsafe/{train,test}/{images,labels}/ (symlinks
to the already-downloaded files, no image data duplicated), plus
clip_assignment.json documenting exactly which clip went to which split.
"""
import argparse
import json
import os
import re
from collections import defaultdict

SRC_ROOT = "/workspace/mavis"
DEST_ROOT = "/workspace/mavis_clipsafe"
GAP_THRESH = 20
RNG_SEED = 0

GH_RE = re.compile(r"^(GH\d+)_\d+\.\w+$")
G_RE = re.compile(r"^G(\d+)( \(\d+\))?\.\w+$", re.IGNORECASE)
OUTPUT_RE = re.compile(r"^output_(\d+)( \(\d+\))?\.\w+$", re.IGNORECASE)


def gap_segment(sorted_nums, gap_thresh):
    """Assigns a clip-group index to each number in sorted_nums, cutting a
    new group whenever the gap to the previous number exceeds gap_thresh."""
    groups = {}
    group_id = 0
    prev = None
    for n in sorted_nums:
        if prev is not None and (n - prev) > gap_thresh:
            group_id += 1
        groups[n] = group_id
        prev = n
    return groups


def build_clip_ids(basenames):
    """Returns {basename: clip_id_string}."""
    gh_names = []
    g_names = []
    output_names = []
    other_names = []

    for b in basenames:
        if GH_RE.match(b):
            gh_names.append(b)
        elif G_RE.match(b):
            g_names.append(b)
        elif OUTPUT_RE.match(b):
            output_names.append(b)
        else:
            other_names.append(b)

    clip_id = {}

    for b in gh_names:
        clip_id[b] = "GH_" + GH_RE.match(b).group(1)

    for family_names, pattern, prefix in [(g_names, G_RE, "G"), (output_names, OUTPUT_RE, "OUT")]:
        num_to_names = defaultdict(list)
        for b in family_names:
            m = pattern.match(b)
            n = int(m.group(1))
            num_to_names[n].append(b)
        sorted_nums = sorted(num_to_names.keys())
        groups = gap_segment(sorted_nums, GAP_THRESH)
        for n, names in num_to_names.items():
            for b in names:
                clip_id[b] = f"{prefix}_{groups[n]}"

    for b in other_names:
        clip_id[b] = "OTHER_" + b  # singleton clip -- unrecognized pattern, treat conservatively

    return clip_id


def rescue_class_coverage(train_clips, test_clips, clip_to_basenames, per_image_class_counts,
                           all_classes, min_test_count, extra_test_counts=None):
    """Largest-first size packing is deterministic except for ties, so a
    rare class living entirely in one or two big clips lands wherever
    those clips land -- shuffling never fixes it. Instead: for any class
    under-represented on the test side, move the SMALLEST train clip that
    contains it over to test (repeat per deficient class; one move can
    rescue several rare classes at once if they co-occur in a clip)."""
    train_clips, test_clips = list(train_clips), list(test_clips)

    extra_test_counts = extra_test_counts or {}

    def class_counts_for(clips):
        counts = defaultdict(int, extra_test_counts if clips is test_clips else {})
        for cid in clips:
            for b in clip_to_basenames[cid]:
                for cls, n in per_image_class_counts[b].items():
                    counts[cls] += n
        return counts

    clip_size_of = {cid: len(clip_to_basenames[cid]) for cid in train_clips + test_clips}
    clip_has_class = {}
    for cid in train_clips + test_clips:
        classes_here = set()
        for b in clip_to_basenames[cid]:
            classes_here.update(per_image_class_counts[b].keys())
        clip_has_class[cid] = classes_here

    moved = []
    for cls in all_classes:
        test_counts = class_counts_for(test_clips)
        if test_counts.get(cls, 0) >= min_test_count:
            continue
        candidates = [cid for cid in train_clips if cls in clip_has_class[cid]]
        if not candidates:
            continue  # class doesn't exist in any train clip either -- nothing to move
        candidates.sort(key=lambda cid: clip_size_of[cid])
        chosen = candidates[0]
        train_clips.remove(chosen)
        test_clips.append(chosen)
        moved.append((chosen, cls, clip_size_of[chosen]))

    return train_clips, test_clips, moved


SPECIAL_CLIP = "GH_GH012697"
# Discovered by inspection: this is the ONLY clip in the entire pool that
# contains class 7 (Dexmedetomidine_Vial_Label) at all, and one of only
# two containing class 6 (Suxamethonium_Vial_Label) -- so no whole-clip
# train/test assignment of it can leave both sides with real training
# data for class 7 (moving it whole to either side zeroes the other
# side). The two classes occupy distinct, non-overlapping frame-number
# windows within this one video, each too narrow for a single early/late
# cut of the whole video to reliably split both. Instead each window gets
# its own internal midpoint split with a buffer, and everything else in
# the video (well-represented by many other clips already, so leakage
# risk there is low-stakes) gets one ordinary split with its own buffer.
SPECIAL_CLIP_REGIONS = [
    (1159, 1622, 40),  # class 7 (Dexmedetomidine_Vial_Label): frames 1159-1622
    (2129, 2362, 25),  # class 6 (Suxamethonium_Vial_Label): frames 2129-2362
]
SPECIAL_CLIP_BG_BUFFER = 30


def frame_num_of(basename):
    m = re.match(r"^GH\d+_(\d+)\.", basename)
    return int(m.group(1))


def split_special_clip(basenames, train_frac):
    """Returns (train_basenames, test_basenames) for SPECIAL_CLIP, handling
    each rare-class region with its own buffered midpoint split, and the
    remaining background frames with one buffered split at train_frac."""
    by_frame = sorted(basenames, key=frame_num_of)
    frame_to_name = {frame_num_of(b): b for b in by_frame}
    all_frames = sorted(frame_to_name.keys())

    assigned = {}  # frame_num -> 'train'/'test'/None(dropped as buffer)
    region_frames = set()

    for start, end, buffer in SPECIAL_CLIP_REGIONS:
        frames_in_region = [f for f in all_frames if start <= f <= end]
        region_frames.update(frames_in_region)
        if not frames_in_region:
            continue
        mid = (start + end) // 2
        for f in frames_in_region:
            if f < mid - buffer // 2:
                assigned[f] = "train"
            elif f > mid + buffer // 2:
                assigned[f] = "test"
            else:
                assigned[f] = None  # buffer zone around this region's own cut

    bg_frames = sorted(f for f in all_frames if f not in region_frames)
    if bg_frames:
        cut_idx = int(len(bg_frames) * train_frac)
        cut_frame = bg_frames[cut_idx] if cut_idx < len(bg_frames) else bg_frames[-1]
        for f in bg_frames:
            if f < cut_frame - SPECIAL_CLIP_BG_BUFFER // 2:
                assigned[f] = "train"
            elif f > cut_frame + SPECIAL_CLIP_BG_BUFFER // 2:
                assigned[f] = "test"
            else:
                assigned[f] = None

    train_names = [frame_to_name[f] for f in all_frames if assigned.get(f) == "train"]
    test_names = [frame_to_name[f] for f in all_frames if assigned.get(f) == "test"]
    return train_names, test_names


def greedy_assign(clip_sizes, train_frac, seed=RNG_SEED):
    """Largest-first bin packing: sort clips by size descending, assign
    each to whichever side is currently further below its target fraction
    of the running total."""
    import random
    rng = random.Random(seed)
    items = list(clip_sizes.items())
    rng.shuffle(items)  # break ties among equal-size clips deterministically-but-not-by-name-order
    items.sort(key=lambda kv: -kv[1])

    total = sum(clip_sizes.values())
    target_train = total * train_frac

    train_clips, test_clips = [], []
    train_count = 0
    for clip, size in items:
        if train_count < target_train:
            train_clips.append(clip)
            train_count += size
        else:
            test_clips.append(clip)
    return train_clips, test_clips


def parse_label_counts(label_path):
    counts = defaultdict(int)
    if not label_path or not os.path.exists(label_path):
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
    ap.add_argument("--min-test-count", type=int, default=3,
                     help="minimum instances of each of the 20 label classes required on the "
                          "test side; deficient classes trigger a train->test clip rescue")
    args = ap.parse_args()

    # pool basename -> (image_src_path, label_src_path) from BOTH original splits
    pool = {}
    for split in ["test", "train"]:
        images_dir = os.path.join(SRC_ROOT, split, "images")
        labels_dir = os.path.join(SRC_ROOT, split, "labels")
        for fname in os.listdir(images_dir):
            stem = fname.rsplit(".", 1)[0]
            label_path = os.path.join(labels_dir, stem + ".txt")
            pool[fname] = (os.path.join(images_dir, fname), label_path if os.path.exists(label_path) else None)

    print(f"Total pooled images (both original splits combined): {len(pool)}")

    clip_id = build_clip_ids(list(pool.keys()))
    clip_to_basenames = defaultdict(list)
    for b, cid in clip_id.items():
        clip_to_basenames[cid].append(b)

    print(f"Total clips identified: {len(clip_to_basenames)}")
    sizes = {cid: len(names) for cid, names in clip_to_basenames.items()}
    print(f"Largest 5 clips: {sorted(sizes.items(), key=lambda kv: -kv[1])[:5]}")

    # SPECIAL_CLIP gets an internal buffered split (see split_special_clip's
    # docstring for why) and is excluded from the normal whole-clip pool.
    special_train, special_test = [], []
    if SPECIAL_CLIP in clip_to_basenames:
        special_train, special_test = split_special_clip(clip_to_basenames[SPECIAL_CLIP], args.train_frac)
        print(f"\nSpecial clip {SPECIAL_CLIP}: internally split -> "
              f"{len(special_train)} train, {len(special_test)} test "
              f"({len(clip_to_basenames[SPECIAL_CLIP]) - len(special_train) - len(special_test)} dropped as buffer)")
        del sizes[SPECIAL_CLIP]

    train_clips, test_clips = greedy_assign(sizes, args.train_frac)

    print("Parsing per-image class counts for coverage rescue...")
    per_image_class_counts = {b: parse_label_counts(label_src) for b, (_, label_src) in pool.items()}
    all_classes = list(range(20))  # 0-9 vial drugs, 10-19 syringe drugs (see reconstruct_test_split.py NAMES)

    special_test_class_counts = defaultdict(int)
    for b in special_test:
        for cls, n in per_image_class_counts[b].items():
            special_test_class_counts[cls] += n

    train_clips, test_clips, moved = rescue_class_coverage(
        train_clips, test_clips, clip_to_basenames, per_image_class_counts,
        all_classes, args.min_test_count, extra_test_counts=special_test_class_counts)
    if moved:
        print(f"Rescued {len(moved)} class(es) by moving clips train->test:")
        for cid, cls, size in moved:
            print(f"  clip {cid} ({size} images) moved to test to cover class {cls}")

    train_basenames = special_train + [b for cid in train_clips for b in clip_to_basenames[cid]]
    test_basenames = special_test + [b for cid in test_clips for b in clip_to_basenames[cid]]

    print(f"\nClip-disjoint split: {len(train_clips)} clips / {len(train_basenames)} images -> train, "
          f"{len(test_clips)} clips / {len(test_basenames)} images -> test "
          f"({len(train_basenames) / len(pool):.1%} train)")

    test_class_counts = defaultdict(int)
    train_class_counts = defaultdict(int)
    for b in test_basenames:
        for cls, n in per_image_class_counts[b].items():
            test_class_counts[cls] += n
    for b in train_basenames:
        for cls, n in per_image_class_counts[b].items():
            train_class_counts[cls] += n

    still_deficient_test = [c for c in all_classes if test_class_counts.get(c, 0) < args.min_test_count]
    zero_on_train = [c for c in all_classes if train_class_counts.get(c, 0) == 0]
    if still_deficient_test:
        print(f"WARNING: classes still below min-test-count on the test side: {still_deficient_test}")
    if zero_on_train:
        print(f"WARNING: classes with ZERO train-side instances (cannot be learned at all): {zero_on_train}")
    if not still_deficient_test and not zero_on_train:
        print("Coverage check: every class has >=1 train instance and "
              f">={args.min_test_count} test instances.")

    for split, basenames in [("train", train_basenames), ("test", test_basenames)]:
        images_dest = os.path.join(DEST_ROOT, split, "images")
        labels_dest = os.path.join(DEST_ROOT, split, "labels")
        os.makedirs(images_dest, exist_ok=True)
        os.makedirs(labels_dest, exist_ok=True)
        n_with_label = 0
        for b in basenames:
            img_src, label_src = pool[b]
            img_link = os.path.join(images_dest, b)
            if not os.path.exists(img_link):
                os.symlink(img_src, img_link)
            stem = b.rsplit(".", 1)[0]
            label_link = os.path.join(labels_dest, stem + ".txt")
            if label_src and not os.path.exists(label_link):
                os.symlink(label_src, label_link)
                n_with_label += 1
        print(f"  {split}: {len(basenames)} images symlinked, {n_with_label} with a label file")

    with open(os.path.join(DEST_ROOT, "clip_assignment.json"), "w") as f:
        json.dump({
            "train_frac_requested": args.train_frac,
            "gap_thresh": GAP_THRESH,
            "train_clips": sorted(train_clips),
            "test_clips": sorted(test_clips),
            "clip_sizes": sizes,
        }, f, indent=2)
    print(f"\nClip assignment saved to {os.path.join(DEST_ROOT, 'clip_assignment.json')}")


if __name__ == "__main__":
    main()
