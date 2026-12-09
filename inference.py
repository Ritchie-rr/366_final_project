"""CLI inference entrypoint for 240-word ASL recognition (.mp4 or .npy)."""
import argparse
import glob
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
import torch

# Add model_src so we reuse the exact same preprocessing and model loader as training
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "model_src"))
from sign_data import preprocess, to_features
from sign_model import load_run


def extract_video_keypoints(video_path: str) -> np.ndarray:
    """Extract (T, 67, 3) MediaPipe Holistic landmarks from a video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    # Run MediaPipe Holistic in tracking mode (static_image_mode=False) across video frames
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            # OpenCV reads BGR; MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            # Pack 67 landmarks per frame: [0:25] upper-body pose, [25:46] left hand, [46:67] right hand
            pts = np.zeros((67, 3), dtype=np.float32)
            if res.pose_landmarks:
                for i in range(25):
                    lm = res.pose_landmarks.landmark[i]
                    pts[i] = [lm.x, lm.y, lm.z]
            if res.left_hand_landmarks:
                for i, lm in enumerate(res.left_hand_landmarks.landmark):
                    pts[25 + i] = [lm.x, lm.y, lm.z]
            if res.right_hand_landmarks:
                for i, lm in enumerate(res.right_hand_landmarks.landmark):
                    pts[46 + i] = [lm.x, lm.y, lm.z]
            frames.append(pts)
    cap.release()
    return np.stack(frames) if frames else np.zeros((1, 67, 3), dtype=np.float32)


@torch.no_grad()  # Disable gradient tracking for faster, lower-memory inference
def predict_file(path: str, model, words: list[str], feature_set: str, device, top_k: int):
    # 1. Load pre-extracted .npy keypoints or extract raw landmarks directly from video
    raw_seq = np.load(path) if path.endswith(".npy") else extract_video_keypoints(path)
    # 2. Shoulder-center & scale-normalize the signer, and interpolate missing gaps
    pos, present = preprocess(raw_seq)
    # 3. Sample 48 evenly spaced frames (train=False disables random augmentation) and compute 561 features
    feats = to_features(pos, present, train=False, feature_set=feature_set)
    # 4. Add batch dimension (1, 48, D), run forward pass, and convert logits to probabilities
    x = torch.from_numpy(feats).unsqueeze(0).to(device)  # (1, 48, D)
    probs = torch.softmax(model(x), dim=-1)[0]
    # 5. Return the Top-K highest-probability English glosses
    confs, idxs = torch.topk(probs, k=min(top_k, len(words)))
    return [(words[i.item()], c.item()) for i, c in zip(idxs, confs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to .mp4, .npy, or directory")
    ap.add_argument("--model-dir", default="backend/models/word240")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    # Load vocabulary list (index 0..239 -> word string) and rebuild trained SignBiLSTM in .eval() mode
    with open(os.path.join(args.model_dir, "labels.json")) as f:
        words = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feature_set = load_run(args.model_dir, len(words), device)

    # Support running on either a single clip or an entire directory of clips
    exts = (".npy", ".mp4", ".mov", ".avi", ".webm")
    if os.path.isdir(args.data):
        files = sorted(p for p in glob.glob(os.path.join(args.data, "*")) if p.lower().endswith(exts))
    else:
        files = [args.data]

    for path in files:
        preds = predict_file(path, model, words, feature_set, device, args.top_k)
        top_str = ", ".join(f"{w} ({p:.1%})" for w, p in preds)
        print(f"{os.path.basename(path)} -> {top_str}")


if __name__ == "__main__":
    main()