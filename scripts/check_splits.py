import csv
import os
import sys
from collections import Counter, defaultdict

# Usage: python scripts/check_splits.py /hpc/<username>/<data-folder>
data_root = sys.argv[1] if len(sys.argv) > 1 else "/hpc/rregistr/366_final_project/data"
manifest_path = os.path.join(data_root, "manifest.csv")
kp_dir = os.path.join(data_root, "keypoints")

with open(manifest_path) as f:
    rows = list(csv.DictReader(f))

print(f"Columns: {list(rows[0].keys())}")
print(f"Total rows in manifest: {len(rows)}")

# 1. Check 1-to-1 word <-> label mapping
label_to_words = defaultdict(set)
word_to_labels = defaultdict(set)
for r in rows:
    label_to_words[int(r["label"])].add(r["word"])
    word_to_labels[r["word"]].add(int(r["label"]))

bad_labels = {k: v for k, v in label_to_words.items() if len(v) != 1}
bad_words = {k: v for k, v in word_to_labels.items() if len(v) != 1}
print(f"Unique words: {len(word_to_labels)} | Label collisions: {len(bad_labels)} | Word collisions: {len(bad_words)}")

# 2. Split totals & per-word counts
split_counts = Counter(r["split"] for r in rows)
print(f"Split totals: {dict(split_counts)}")

per_word_split = defaultdict(Counter)
for r in rows:
    per_word_split[r["word"]][r["split"]] += 1

for s in split_counts:
    missing_words = [w for w in word_to_labels if per_word_split[w][s] == 0]
    counts = [per_word_split[w][s] for w in word_to_labels]
    print(f"  '{s}': {len(missing_words)} missing words | clips/word min={min(counts)}, median={sorted(counts)[len(counts)//2]}, max={max(counts)}")

# 3. Check duplicate clip_ids or cross-split overlap
by_split_ids = defaultdict(set)
for r in rows:
    by_split_ids[r["split"]].add(r["clip_id"])

total_unique_ids = sum(len(v) for v in by_split_ids.values())
print(f"Unique clip_ids across splits: {total_unique_ids} (duplicates={len(rows) - total_unique_ids})")
splits = list(by_split_ids.keys())
for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        overlap = by_split_ids[splits[i]] & by_split_ids[splits[j]]
        print(f"  Clip overlap {splits[i]} vs {splits[j]}: {len(overlap)}")

# 4. Verify every clip_id has a matching .npy file
missing_npy = [r["clip_id"] for r in rows if not os.path.exists(os.path.join(kp_dir, r["clip_id"] + ".npy"))]
print(f"Missing .npy files: {len(missing_npy)}")