"""Tune the sliding-window decoder on val sentences, then check the best settings once on test."""
import argparse
import itertools
import json
import os
import random

import numpy as np
import torch

from sign_data import preprocess, read_manifest, to_features
from sign_model import load_run
from test_sentence import build_synthetic_sentence, levenshtein

DEFAULT_DATA_ROOT = os.environ.get(
    "ASL_DATA_ROOT",
    "/hpc/gkobea/asl-data"
    if os.environ.get("USER") == "gkobea"
    else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)

DEFAULT = (48, 8, 0.45, 2)  # win_size, stride, conf_thresh, min_hits used so far


@torch.no_grad()
def window_probs(model, raw_seq, device, win_size, stride, feature_set):
    """Top-1 word index and confidence for every window of one sentence."""
    pos, present = preprocess(raw_seq)
    T = len(pos)
    if T <= win_size:
        windows = [(0, T)]
    else:
        windows = [(s, s + win_size) for s in range(0, T - win_size + 1, stride)]
    batch = np.stack([to_features(pos[s:e], present[s:e], train=False, feature_set=feature_set)
                      for s, e in windows])
    probs = torch.softmax(model(torch.from_numpy(batch).to(device)), dim=1).cpu()
    conf, idx = probs.max(dim=1)
    return idx.tolist(), conf.tolist()


def collapse(idx, conf, words, conf_thresh, min_hits):
    """Same rule as test_sentence.decode_sequence, applied to saved window predictions."""
    decoded, last, streak = [], None, 0
    for i, c in zip(idx, conf):
        if c < conf_thresh:
            last, streak = None, 0
            continue
        w = words[i]
        if w == last:
            streak += 1
        else:
            last, streak = w, 1
        if streak == min_hits and (not decoded or decoded[-1] != w):
            decoded.append(w)
    return decoded


def score(sentences, cache, words, win, stride, thresh, hits):
    edits = total = predicted = 0
    for k, (_, gt) in enumerate(sentences):
        pred = collapse(*cache[(win, stride)][k], words, thresh, hits)
        edits += levenshtein(gt, pred)
        total += len(gt)
        predicted += len(pred)
    return edits / total, predicted / total


def make_sentences(rows, data_root, split, n, words_per, seed):
    random.seed(seed)
    return [build_synthetic_sentence(rows, data_root, words_per, split) for _ in range(n)]


def run_split(model, sentences, words, device, feature_set, sizes):
    cache = {}
    for win, stride in sizes:
        cache[(win, stride)] = [window_probs(model, seq, device, win, stride, feature_set)
                                for seq, _ in sentences]
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--run-name", default="final_hand_aug_attn_s44")
    ap.add_argument("--num-sentences", type=int, default=100)
    ap.add_argument("--words-per-sentence", type=int, default=4)
    args = ap.parse_args()

    run_dir = os.path.join(args.data_root, "runs", args.run_name)
    with open(os.path.join(run_dir, "labels.json")) as f:
        words = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feature_set = load_run(run_dir, len(words), device)
    rows, _ = read_manifest(args.data_root)

    win_sizes, strides = [32, 40, 48], [4, 8, 12]
    threshes = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
    hits = [1, 2, 3]

    # ---- sweep on val ----
    val = make_sentences(rows, args.data_root, "val", args.num_sentences, args.words_per_sentence, 42)
    cache = run_split(model, val, words, device, feature_set, itertools.product(win_sizes, strides))
    results = []
    for win, stride, th, h in itertools.product(win_sizes, strides, threshes, hits):
        wer, ratio = score(val, cache, words, win, stride, th, h)
        results.append((wer, ratio, win, stride, th, h))
    results.sort()

    print(f"VAL sweep: {len(results)} settings x {len(val)} sentences "
          f"({len(val) * args.words_per_sentence} words)")
    print("rank   WER  words_out/words_in  win stride thresh hits")
    for r, (wer, ratio, win, stride, th, h) in enumerate(results[:15], 1):
        print(f"{r:4d} {wer:6.1%}  {ratio:17.2f}  {win:4d} {stride:6d} {th:6.2f} {h:4d}")
    dflt = next(x for x in results if x[2:] == DEFAULT)
    print(f"current settings {DEFAULT}: WER {dflt[0]:.1%}, words_out/words_in {dflt[1]:.2f}, "
          f"rank {results.index(dflt) + 1}/{len(results)}")

    out_csv = os.path.join(run_dir, "window_sweep_val.csv")
    with open(out_csv, "w") as f:
        f.write("wer,words_out_per_word_in,win_size,stride,conf_thresh,min_hits\n")
        for wer, ratio, win, stride, th, h in results:
            f.write(f"{wer:.4f},{ratio:.3f},{win},{stride},{th},{h}\n")
    print(f"saved {out_csv}")

    # ---- one check on test: best val settings vs current settings ----
    best = results[0][2:]
    test = make_sentences(rows, args.data_root, "test", args.num_sentences, args.words_per_sentence, 7)
    tcache = run_split(model, test, words, device, feature_set, {best[:2], DEFAULT[:2]})
    for name, cfg in [("current", DEFAULT), ("best-on-val", best)]:
        wer, ratio = score(test, tcache, words, *cfg)
        print(f"TEST {name:12s} win={cfg[0]} stride={cfg[1]} thresh={cfg[2]} hits={cfg[3]}: "
              f"WER {wer:.1%} ({ratio:.2f} words out per word in)")
    with open(os.path.join(run_dir, "window_best.json"), "w") as f:
        json.dump(dict(zip(["win_size", "stride", "conf_thresh", "min_hits"], best)), f, indent=2)


if __name__ == "__main__":
    main()
