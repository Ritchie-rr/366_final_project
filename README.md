# 240-Word ASL Sign Language Recognition

A real-time deep learning pipeline for recognizing 240 American Sign Language (ASL) glosses and translating continuous multi-sign sentences from MediaPipe Holistic pose and hand keypoint sequences, built with PyTorch, FastAPI, and Weights & Biases (CoreWeave Forge).

## Project Structure

```text
366_final_project/
├── README.md                     # Project documentation and workflow guide
├── contribution.md               # Team member contributions breakdown
├── prompt_history_example.pdf    # Documented AI coding and research prompt history
├── requirements.txt              # Python dependencies (PyTorch, MediaPipe, FastAPI, wandb)
├── train.py                      # Root training entrypoint with CoreWeave Forge (W&B) logging
├── inference.py                  # Root CLI inference entrypoint for video (.mp4) or keypoint (.npy) inputs
├── data_src/                     # Dataset preparation, MediaPipe extraction, and feature engineering
│   ├── sign_data.py              # Shoulder normalization, missing-hand masking, augmentation, hand features
│   ├── mediaPipe.py              # MediaPipe Holistic keypoint extraction utilities
│   ├── preprocess_media.py       # Video trimming and landmark preprocessing
│   └── videoDataCreator.py       # Custom sign video recording and dataset builder
├── model_src/                    # Neural network architecture, evaluation, and SLURM scripts
│   ├── sign_model.py             # 2-layer Bidirectional LSTM with temporal attention pooling (SignBiLSTM)
│   ├── eval_model.py             # Held-out test accuracy, calibration, and confusion-pair audit
│   ├── test_sentence.py          # Sliding-window continuous sentence decoder and WER benchmark
│   ├── sweep_window.py           # Window size, stride, and confidence threshold sweep
│   ├── sync_wandb.py             # Syncs historical CSV runs to Weights & Biases
│   └── train_signs.sbatch        # SLURM GPU batch script for HPC training
├── backend/                      # Real-time inference server and trained checkpoint
│   ├── server.py                 # FastAPI + CUDA WebSocket server for low-latency live prediction
│   ├── translate.py              # ASL gloss-to-English grammar translator
│   └── models/word240/           # Exported production weights (best.pt, labels.json, results.json)
├── frontend/                     # Interactive web studio and evaluation visuals
│   ├── index.html                # Browser-based MediaPipe Holistic studio, skeleton overlay & TTS
│   └── confusion_matrix.png      # Held-out test set confusion matrix
├── vocab/                        # 240-gloss vocabulary definitions and build scripts
│   ├── build_vocab.py
│   ├── vocab_240.json
│   └── VOCABULARY.md
└── data/                         # Dataset directory / symlink (ignored by Git)
    ├── manifest.csv              # Master split manifest (clip_id, word, label 0-239, split, signer)
    ├── keypoints/                # Extracted (T, 67, 3) NumPy arrays (25 pose + 21 left + 21 right)
    └── runs/                     # Saved training checkpoints, history.csv, per_word.csv, results.json
```

## Environment Setup

### HPC Cluster (Training & Evaluation)
Activate the Conda environment on the Hamilton HPC cluster:

```bash
conda activate asl_mp
```

*(If running on a fresh environment, install dependencies via `pip install -r requirements.txt` and authenticate Weights & Biases once with `wandb login`.)*

### Local Machine (Live Web Demo & CLI Inference)
Activate the local Python virtual environment on Windows:

```powershell
C:\venvs\asl_local\Scripts\Activate.ps1
```

## Pipeline Workflow

### 1. Run CLI Inference (`inference.py`)
Run predictions directly from the terminal on a single video (`.mp4`, `.webm`, `.avi`, `.mov`), a pre-extracted `.npy` keypoint array, or a directory of test files:

```bash
python inference.py --data /example/data1
```

Optional flags:
- `--model-dir backend/models/word240`: Path to directory containing `best.pt`, `labels.json`, and `results.json`.
- `--top-k 5`: Number of top gloss candidates and confidence scores to display.

### 2. Train the 240-Word Model (`train.py`)
Submit the SLURM GPU job on the HPC cluster to train `SignBiLSTM` with `AdamW`, `OneCycleLR`, class-balanced sampling (`WeightedRandomSampler`), label smoothing, and Weights & Biases experiment tracking:

```bash
sbatch model_src/train_signs.sbatch \
  --run-name step1_hand_aug_attn_s44 \
  --features hand \
  --strong-augment \
  --pooling attention \
  --wandb
```

Monitor queue status and live epoch logs:

```bash
squeue -u $USER
tail -f logs/train_<JOB_ID>.out
```

Training artifacts (`best.pt`, `labels.json`, `history.csv`, `per_word.csv`, and `results.json`) are saved to `data/runs/<run-name>/`, and learning curves stream to CoreWeave Forge (`forge.coreweave.com/wandb`). To upload older local runs without retraining:

```bash
python model_src/sync_wandb.py --run-dir data/runs/<run-name> --project cs366-asl-240
```

### 3. Evaluate Sign Differentiation (`model_src/eval_model.py`)
Audit Top-1 / Top-3 / Top-5 accuracy on unseen test signers, check confidence calibration, and export the most frequently confused word pairs to `confusion_pairs.csv`:

```bash
python model_src/eval_model.py --data-root data --run-name step1_hand_aug_attn_s44
```

### 4. Test Continuous Sentence Decoding (`model_src/test_sentence.py`)
Evaluate multi-sign sentence segmentation using a sliding window (`--win-size 48`, `--stride 8`) with confidence and stability filtering:

- **Synthetic multi-sign sentence benchmark (computes Word Error Rate):**
  ```bash
  python model_src/test_sentence.py --data-root data --run-name step1_hand_aug_attn_s44 --num-synthetic 15 --words-per-sentence 4
  ```

- **Decode a custom multi-word `.npy` recording with a frame-by-frame timeline:**
  ```bash
  python model_src/test_sentence.py --data-root data --run-name step1_hand_aug_attn_s44 --npy path/to/sentence.npy
  ```

- **Key decoding parameters:**
  - `--conf-thresh` (default `0.45`): Minimum softmax probability required to accept a window prediction and reject transition frames.
  - `--min-hits` (default `2`): Consecutive windows that must agree on a gloss before emitting it.
  - `--stride` (default `8`): Frame step between adjacent sliding windows.

### 5. Launch the Real-Time Web Demo (`backend/server.py`)
Start the FastAPI WebSocket server locally to run live browser-side MediaPipe Holistic tracking with GPU-accelerated inference and English sentence translation:

```bash
uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to access the live signing studio and presentation deck.

## Model & Feature Overview

- **Signer-Disjoint Dataset:** 10,871 video clips across 240 ASL glosses drawn from ASL Citizen and WLASL, partitioned with strict signer separation across `train`, `val`, and `test` splits to prevent data leakage.
- **Input Representation (`48 × D`):** Each sequence of 67 upper-body and hand landmarks (`25` pose + `21` left hand + `21` right hand) is centered on the signer's mid-shoulder midpoint, scaled by inter-shoulder width, interpolated across short tracking gaps, resampled to 48 frames, and augmented with frame-to-frame velocities, binary hand-visibility flags, and intra-hand geometric descriptors (`--features hand`, capturing finger flexion angles and pairwise fingertip/palm distances).
- **Architecture (`SignBiLSTM`, ~2.86M parameters):** Frame-wise linear projection (`LayerNorm`, `ReLU`, `Dropout`) followed by a 2-layer Bidirectional LSTM (`hidden_size=256`), a learned temporal attention pooling layer that weights discriminative motion stroke frames over idle transitions, and a 240-class linear classifier.