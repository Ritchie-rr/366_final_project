"""Test continuous multi-sign sentences using a sliding window over the 240-word model."""
import argparse
import json
import os
import random

import numpy as np
import torch

from sign_data import preprocess, read_manifest, to_features
from sign_model import load_run


DEFAULT_DATA_ROOT = os.environ.get(
    "ASL_DATA_ROOT",
    "/hpc/gkobea/asl-data"
    if os.environ.get("USER") == "gkobea"
    else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)

def levenshtein(ref, hyp):
    """Word-level edit distance for Word Error Rate (WER)."""
    dp = [[i + j if i * j == 0 else 0 for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1]


@torch.no_grad()
def decode_sequence(model, raw_seq, words, device, win_size=48, stride=8,
                    conf_thresh=0.45, min_hits=2, verbose=False, feature_set="base"):
    """Slide a window across (T, 67, 3) keypoints and collapse stable detections into a sentence."""
    pos, present = preprocess(raw_seq)
    T = len(pos)
    if T <= win_size:
        windows = [(0, T)]
    else:
        windows = [(s, min(s + win_size, T)) for s in range(0, T - win_size + 1, stride)]

    batch = np.stack([to_features(pos[s:e], present[s:e], train=False, feature_set=feature_set)
                      for s, e in windows])
    probs = torch.softmax(model(torch.from_numpy(batch).to(device)), dim=1).cpu()

    # Collapse consecutive predictions that pass confidence and stability thresholds
    decoded = []
    last_word, streak = None, 0
    for (s, e), p in zip(windows, probs):
        top2_vals, top2_idx = p.topk(2)
        w1, c1 = words[int(top2_idx[0])], float(top2_vals[0])
        w2, c2 = words[int(top2_idx[1])], float(top2_vals[1])

        if verbose:
            flag = "KEEP" if c1 >= conf_thresh else "skip"
            print(f"  frames {s:3d}-{e:3d} | {flag:4s} | 1st: {w1:15s} ({c1:.2f}) | 2nd: {w2:15s} ({c2:.2f})")

        if c1 < conf_thresh:
            last_word, streak = None, 0
            continue

        if w1 == last_word:
            streak += 1
        else:
            last_word, streak = w1, 1

        if streak == min_hits and (not decoded or decoded[-1] != w1):
            decoded.append(w1)

    return decoded


def build_synthetic_sentence(rows, data_root, num_words=4, split="val"):
    """Concatenate random held-out clips with short linear transition bridges."""
    split_rows = [r for r in rows if r["split"] == split]
    chosen = random.sample(split_rows, num_words)
    segments, ground_truth = [], []

    for idx, r in enumerate(chosen):
        seq = np.load(os.path.join(data_root, "keypoints", r["clip_id"] + ".npy"))
        if idx > 0 and len(segments[-1]) > 0 and len(seq) > 0:
            # 10-frame transition bridge between signs
            # Keep NaN for undetected parts so preprocess() does not treat them as real points
            start_pose = segments[-1][-1]
            end_pose = seq[0]
            alphas = np.linspace(0, 1, 12)[1:-1, None, None]
            bridge = (start_pose * (1 - alphas) + end_pose * alphas).astype(np.float32)
            segments.append(bridge)
        segments.append(seq)
        ground_truth.append(r["word"])

    return np.concatenate(segments, axis=0), ground_truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--npy", default="", help="Path to a single multi-word .npy keypoint file")
    ap.add_argument("--num-synthetic", type=int, default=15, help="Number of synthetic test sentences")
    ap.add_argument("--words-per-sentence", type=int, default=4)
    ap.add_argument("--win-size", type=int, default=48)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--conf-thresh", type=float, default=0.45)
    ap.add_argument("--min-hits", type=int, default=2)
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="use val while comparing models; use test only for the final model")
    args = ap.parse_args()

    run_dir = os.path.join(args.data_root, "runs", args.run_name)
    with open(os.path.join(run_dir, "labels.json")) as f:
        words = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feature_set = load_run(run_dir, len(words), device)

    if args.npy:
        seq = np.load(args.npy)
        print(f"Decoding {args.npy} ({len(seq)} frames):")
        pred = decode_sequence(model, seq, words, device, args.win_size, args.stride,
                               args.conf_thresh, args.min_hits, verbose=True, feature_set=feature_set)
        print("\nPredicted Sentence:", " ".join(pred) if pred else "(no signs above threshold)")
        return

    rows, _ = read_manifest(args.data_root)
    random.seed(42)
    total_edits, total_words = 0, 0
    for i in range(1, args.num_synthetic + 1):
        seq, gt = build_synthetic_sentence(rows, args.data_root, args.words_per_sentence, args.split)
        pred = decode_sequence(model, seq, words, device, args.win_size, args.stride,
                               args.conf_thresh, args.min_hits, verbose=(i == 1), feature_set=feature_set)
        edits = levenshtein(gt, pred)
        total_edits += edits
        total_words += len(gt)
        print(f"[{i:02d}] True: {' '.join(gt):45s} | Pred: {' '.join(pred)}")

    print(f"\nSentence Word Error Rate (WER): {total_edits / total_words:.2%} "
          f"(lower is better; {total_words - total_edits}/{total_words} words matched)")


if __name__ == "__main__":
    main()