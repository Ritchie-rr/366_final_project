# 240-Word ASL Sign Language Recognition

A deep learning pipeline for recognizing 240 American Sign Language (ASL) words and decoding continuous multi-sign sentences from pose and hand keypoint sequences, built with MediaPipe and PyTorch on an HPC cluster.

## Project Structure

```text
366_final_project/
├── README.md                     # Project documentation and workflow guide
├── data/
│   ├── manifest.csv              # Master metadata mapping clip_id -> word, label (0-239), split, signer
│   ├── keypoints/                # Extracted (T, 67, 3) NumPy arrays (25 pose + 21 left + 21 right landmarks)
│   ├── feature_extraction/       # MediaPipe extraction scripts and SLURM job files
│   └── runs/                     # Saved checkpoints (best.pt), labels.json, history.csv, results.json
├── scripts/
│   └── check_splits.py           # Verifies 240-word coverage, zero split overlap, and keypoint completeness
├── src/
│   ├── sign_data.py              # Shoulder normalization, gap interpolation, augmentation, (48, 405) features
│   ├── sign_model.py             # 2-layer Bidirectional LSTM (SignBiLSTM)
│   ├── train_signs.py            # Training, validation, early stopping, and held-out test evaluation
│   ├── train_signs.sbatch        # SLURM GPU batch script for training
│   ├── eval_model.py             # Confusion-pair audit and confidence calibration on the test split
│   ├── test_sentence.py          # Sliding-window multi-sign sentence decoder and WER benchmark
│   └── legacy/                   # Initial 6-phrase prototype files (model.py, train.py, dataloader.py, config.py)
├── backend/                      # Inference API for real-time sign prediction
└── frontend/                     # Web application interface
```

## Environment Setup

Activate the PyTorch CUDA virtual environment on the HPC cluster:

```bash
source /hpc/rregistr/366_final_project/asl_env/bin/activate
```

## Pipeline Workflow

### 1. Verify Dataset Splits & Keypoints
Confirm that all 240 words appear across `train` (5,758 clips), `val` (1,091 clips), and `test` (3,613 clips) with zero duplicate IDs and zero missing `.npy` files:

```bash
python scripts/check_splits.py
```

### 2. Train the 240-Word Model (GPU)
Submit the SLURM GPU job to train `SignBiLSTM` using `AdamW`, `OneCycleLR`, class-balanced sampling (`WeightedRandomSampler`), label smoothing, and early stopping:

```bash
sbatch src/train_signs.sbatch
```

Monitor queue status and live epoch logs:

```bash
squeue -u $USER
tail -f logs/train_<JOB_ID>.out
```

Training outputs (`best.pt`, `labels.json`, `history.csv`, `per_word.csv`, and `results.json`) are saved to `data/runs/baseline/`.

### 3. Evaluate Sign Differentiation (`src/eval_model.py`)
Audit Top-1 / Top-3 / Top-5 test accuracy, confidence calibration, and the most frequently confused word pairs (exported to `data/runs/baseline/confusion_pairs.csv`):

```bash
python src/eval_model.py --data-root data --run-name baseline
```

### 4. Test Continuous Sentence Decoding (`src/test_sentence.py`)
Evaluate how well the model separates back-to-back signs in continuous sentences using a sliding window (`--win-size 48`, `--stride 8`) with confidence and stability filtering:

- **Synthetic multi-sign sentence benchmark (computes Word Error Rate):**
  ```bash
  python src/test_sentence.py --data-root data --run-name baseline --num-synthetic 15 --words-per-sentence 4
  ```

- **Decode a custom multi-word `.npy` keypoint recording (with frame-by-frame timeline):**
  ```bash
  python src/test_sentence.py --data-root data --run-name baseline --npy path/to/sentence.npy
  ```

- **Key sentence-decoding parameters to tune:**
  - `--conf-thresh` (default `0.45`): Minimum softmax probability required to accept a window prediction and reject transition frames.
  - `--min-hits` (default `2`): Consecutive windows that must agree on the same word before emitting it.
  - `--stride` (default `8`): Frame step between sliding windows (smaller values catch faster signs).

## Model & Feature Overview

- **Input Representation (`48 × 405`):** Each clip is centered on the signer's shoulder midpoint, scaled by shoulder width, linearly interpolated across short tracking gaps, resampled to 48 frames, and concatenated with frame-to-frame velocity vectors and body-part detection flags (`201` positions + `201` velocities + `3` flags).
- **Architecture (`SignBiLSTM`):** Frame-wise linear projection (`405 → 256` with `LayerNorm`, `ReLU`, and `Dropout`) followed by a 2-layer Bidirectional LSTM (`hidden_size=256`), temporal mean pooling across all frames, and a 240-class linear classifier.