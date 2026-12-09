"""Audit how well the trained 240-word model differentiates between signs."""
import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from sign_data import SignDataset, read_manifest
from sign_model import load_run

DEFAULT_DATA_ROOT = os.environ.get(
    "ASL_DATA_ROOT",
    "/hpc/gkobea/asl-data"
    if os.environ.get("USER") == "gkobea"
    else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)


@torch.no_grad()  # Disable autograd since we are only auditing predictions
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--batch-size", type=int, default=64)
    # Default to "val" during model iteration; only run on "test" for final error analysis
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="use val while comparing models; use test only for the final model")
    args = ap.parse_args()

    run_dir = os.path.join(args.data_root, "runs", args.run_name)
    with open(os.path.join(run_dir, "labels.json")) as f:
        words = json.load(f)

    # Rebuild the exact SignBiLSTM variant (features, pooling, dropout) and load best.pt in .eval() mode
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feature_set = load_run(run_dir, len(words), device)

    # Load evaluation split with train=False (uniform 48-frame sampling, zero augmentation)
    rows, _ = read_manifest(args.data_root)
    eval_set = SignDataset(rows, args.data_root, args.split, train=False, feature_set=feature_set)
    loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False)

    confusions = Counter()
    correct_confs, wrong_confs = [], []
    top1_hits, top3_hits, top5_hits, total = 0, 0, 0, 0

    for x, y in loader:
        # Convert raw logits to probabilities and grab the top 5 predicted glosses per clip
        probs = torch.softmax(model(x.to(device)), dim=1).cpu()
        top5 = probs.topk(5, dim=1)
        for i in range(len(y)):
            true_idx = int(y[i])
            preds = top5.indices[i].tolist()
            confs = top5.values[i].tolist()
            total += 1
            if preds[0] == true_idx:
                top1_hits += 1
                correct_confs.append(confs[0])  # Track model confidence on right predictions
            else:
                wrong_confs.append(confs[0])    # Track model confidence on mistakes (calibration check)
                confusions[(words[true_idx], words[preds[0]])] += 1
            if true_idx in preds[:3]:
                top3_hits += 1
            if true_idx in preds[:5]:
                top5_hits += 1

    # Report Top-1 / Top-3 / Top-5 accuracy and confidence calibration (right vs. wrong)
    print(f"{args.split} clips: {total}")
    print(f"Top-1: {top1_hits / total:.2%} | Top-3: {top3_hits / total:.2%} | Top-5: {top5_hits / total:.2%}")
    print(f"Mean confidence when RIGHT: {np.mean(correct_confs):.3f} | when WRONG: {np.mean(wrong_confs):.3f}\n")

    # Print and export the most frequent (true_word -> predicted_word) errors for error analysis
    print("Top 25 Most Confused Word Pairs (True Sign -> Predicted Sign):")
    for (true_w, pred_w), count in confusions.most_common(25):
        print(f"  {true_w:18s} -> {pred_w:18s} ({count} times)")

    out_csv = os.path.join(run_dir, f"confusion_pairs_{args.split}.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_word", "predicted_word", "count"])
        for (true_w, pred_w), count in confusions.most_common():
            writer.writerow([true_w, pred_w, count])
    print(f"\nSaved full confusion list to {out_csv}")


if __name__ == "__main__":
    main()