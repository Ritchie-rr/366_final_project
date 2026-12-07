# backend/server.py
"""Live ASL backend for the 240-word model.

Supports two WebSocket modes:
  1. /stream : real-time (T, 67, 3) landmarks extracted in the browser (sub-15ms GPU inference)
  2. /video  : fallback base64 WebM/MP4 clip processed server-side with MediaPipe Holistic
Run:  python backend/server.py
"""
import base64
import json
import os
import sys
import tempfile
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from sign_data import preprocess, to_features  # noqa: E402
from sign_model import load_run  # noqa: E402
from translate import translate  # noqa: E402

MODEL_DIR = os.environ.get("ASL_MODEL_DIR", os.path.join(HERE, "models", "word240"))
POSE_POINTS, HAND_POINTS = 25, 21
TOTAL_POINTS = POSE_POINTS + 2 * HAND_POINTS
MAX_SIDE = 640
MIN_FRAMES = 8
TRIM_PAD = 12
TOP_K = 5

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")

with open(os.path.join(MODEL_DIR, "labels.json")) as f:
    LABELS = json.load(f)
model, FEATURE_SET = load_run(MODEL_DIR, len(LABELS), device)


def _landmarks(lms, n):
    if lms is None:
        return np.full((n, 3), np.nan, dtype=np.float32)
    return np.array([[p.x, p.y, p.z] for p in lms.landmark[:n]], dtype=np.float32)


def extract_keypoints(video_path):
    """Video file -> (T, 67, 3) raw keypoints, NaN where a part was not found."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1,
                                        refine_face_landmarks=False) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if max(h, w) > MAX_SIDE:
                s = MAX_SIDE / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(np.concatenate([
                _landmarks(res.pose_landmarks, POSE_POINTS),
                _landmarks(res.left_hand_landmarks, HAND_POINTS),
                _landmarks(res.right_hand_landmarks, HAND_POINTS),
            ]))
    cap.release()
    if not frames:
        raise RuntimeError("no frames could be read from the video")
    return np.stack(frames)


@torch.no_grad()
def predict(raw):
    """(T, 67, 3) keypoints -> list of (word, confidence), best first."""
    pos, present = preprocess(raw)
    x = to_features(pos, present, train=False, feature_set=FEATURE_SET)
    probs = torch.softmax(model(torch.from_numpy(x[None]).to(device)), dim=1)[0].cpu()
    conf, idx = probs.topk(TOP_K)
    return [(LABELS[int(i)], float(c)) for c, i in zip(conf, idx)]


def classify_keypoints(raw: np.ndarray):
    t0 = time.perf_counter()
    hand_idx = np.where((~np.isnan(raw[:, POSE_POINTS:, 0])).any(axis=1))[0]
    if len(raw) < MIN_FRAMES:
        return {"error": f"clip too short ({len(raw)} frames — hold sign slightly longer)"}
    if len(hand_idx) == 0:
        return {"error": "no hands detected — keep hands in camera view"}

    total = len(raw)
    raw_trimmed = raw[max(0, hand_idx[0] - TRIM_PAD): hand_idx[-1] + TRIM_PAD + 1]
    top = predict(raw_trimmed)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "prediction": top[0][0],
        "confidence": top[0][1],
        "top": [{"word": w, "confidence": c} for w, c in top],
        "frames": total,
        "used_frames": len(raw_trimmed),
        "hand_frames": len(hand_idx),
        "inference_ms": elapsed_ms,
    }


def classify_video_bytes(video_bytes, fmt="webm"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{fmt}") as f:
        f.write(video_bytes)
        path = f.name
    try:
        raw = extract_keypoints(path)
    finally:
        os.unlink(path)
    return classify_keypoints(raw)


def parse_keypoints_payload(frames_list) -> np.ndarray:
    arr = np.full((len(frames_list), TOTAL_POINTS, 3), np.nan, dtype=np.float32)
    for t, frame in enumerate(frames_list):
        if not frame:
            continue
        for j in range(min(len(frame), TOTAL_POINTS)):
            pt = frame[j]
            if pt is not None and len(pt) >= 3 and pt[0] is not None:
                arr[t, j, 0] = float(pt[0])
                arr[t, j, 1] = float(pt[1])
                arr[t, j, 2] = float(pt[2])
    return arr


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Candidate(BaseModel):
    word: str
    confidence: float = Field(ge=0, le=1)


class Sentence(BaseModel):
    signs: list[list[Candidate]] = Field(min_length=1, max_length=20)


@app.post("/translate")
def translate_sentence(body: Sentence):
    known = set(LABELS)
    for cands in body.signs:
        if not 1 <= len(cands) <= 3 or any(c.word not in known for c in cands):
            raise HTTPException(422, "each sign needs 1-3 words from the vocabulary")
    result = translate([[c.model_dump() for c in cands] for cands in body.signs])
    print(" ".join(c[0].word.upper() for c in body.signs), "->", result["english"],
          f"[{result['source']}] {result['note']}")
    return result


@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "ASL Recognition Backend Running",
        "device": str(device),
        "model_dir": MODEL_DIR,
        "num_words": len(LABELS),
        "labels": LABELS,
        "endpoints": ["/stream (live keypoints)", "/video (base64 clip)", "/translate"],
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": True, "device": str(device)}


@app.websocket("/stream")
async def stream_ws(ws: WebSocket):
    await ws.accept()
    print("Keypoint stream WebSocket connected")
    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
                frames_list = data["keypoints"]
                if not isinstance(frames_list, list):
                    raise ValueError("keypoints must be a list")
                raw = parse_keypoints_payload(frames_list)
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
                await ws.send_text(json.dumps({"error": f"invalid keypoint payload: {e}"}))
                continue

            try:
                result = classify_keypoints(raw)
            except Exception as e:
                result = {"error": f"inference failed: {e}"}

            if "prediction" in result:
                guesses = ", ".join(f"{t['word']} {t['confidence']:.0%}" for t in result["top"][:3])
                print(f"[GPU {result['inference_ms']}ms] {result['frames']}f -> {guesses}")
            else:
                print(result["error"])
            await ws.send_text(json.dumps(result))
    except WebSocketDisconnect:
        print("Keypoint stream WebSocket disconnected")


@app.websocket("/video")
async def video_ws(ws: WebSocket):
    await ws.accept()
    print("Video WebSocket connected")
    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
                video_bytes = base64.b64decode(data["video"])
            except (json.JSONDecodeError, KeyError, ValueError):
                await ws.send_text(json.dumps({"error": "expected JSON with base64 'video'"}))
                continue
            try:
                result = classify_video_bytes(video_bytes, data.get("format", "webm"))
            except Exception as e:
                result = {"error": f"video processing failed: {e}"}
            await ws.send_text(json.dumps(result))
    except WebSocketDisconnect:
        print("Video WebSocket disconnected")


if __name__ == "__main__":
    print(f"Device: {device} | model: {MODEL_DIR} | {len(LABELS)} words | features: {FEATURE_SET}")
    uvicorn.run(app, host="127.0.0.1", port=8000)