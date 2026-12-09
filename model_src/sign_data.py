"""Data loading for the 240-word model.

Reads the (T, 67, 3) keypoint files from data/feature_extraction and turns each
clip into a fixed (NUM_FRAMES, FEATURE_DIM) array:
    1. normalize to the signer's body (centered on the shoulders, scaled by their width)
    2. fill short gaps where a body part was not detected
    3. sample NUM_FRAMES frames
    4. add frame-to-frame motion and body-part-detected flags

The live app must call preprocess() and to_features() too, so it sees the same input.
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

NUM_FRAMES = 48
NUM_POINTS = 67
PARTS = ((0, 25), (25, 46), (46, 67))    # pose, left hand, right hand
L_SHOULDER, R_SHOULDER = 11, 12
FEATURE_DIM = NUM_POINTS * 3 * 2 + len(PARTS)   # this will be equal to 405...it includes the upper body position values, it's motion and parts whether left, right, pose

# MediaPipe left/right pose pairs, used to mirror a signer... these are postions that of the body that can be swapped
_POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
               (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)]
MIRROR = np.arange(NUM_POINTS)
for a, b in _POSE_PAIRS:
    MIRROR[a], MIRROR[b] = b, a # this part swaps pose landmarks
MIRROR[25:46], MIRROR[46:67] = np.arange(46, 67), np.arange(25, 46) # this swaps the left and right cordinates

# Hand-shape features: three bend angles per finger, measured at consecutive joints
_FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
_JOINTS = np.array([(f[i], f[i + 1], f[i + 2]) for f in _FINGERS for i in range(3)]) # 15
HAND_FEATURE_DIM = 2 * (21 * 3 + len(_JOINTS))    # =156  wrist-relative points + bend angles, both hands


def feature_dim(feature_set="base"):
    """Return the number of input values for one frame.

    The base setup has 405 values: positions, motion, and three detection flags.
    The hand setup adds 156 hand-shape values, for 561 total.
    """
    return FEATURE_DIM + (HAND_FEATURE_DIM if feature_set == "hand" else 0) # this will be 561 or 405


def hand_shape(hand):
    """Create extra hand-shape features from one hand's landmarks.

    `hand` has shape (frames, 21 landmarks, 3 coordinates). The returned array
    has 78 values per frame: 63 wrist-relative coordinates and 15 bend-related
    values (cosines of angles made by consecutive landmark triples).
    """
    rel = hand - hand[:, :1]
    size = np.linalg.norm(rel[:, 9], axis=1)
    size[size < 1e-3] = 1.0
    scaled = np.clip(rel / size[:, None, None], -5, 5)
    u = hand[:, _JOINTS[:, 0]] - hand[:, _JOINTS[:, 1]]
    v = hand[:, _JOINTS[:, 2]] - hand[:, _JOINTS[:, 1]]
    bend = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    return np.concatenate([scaled.reshape(len(hand), -1), bend], axis=1)


def _fill_gaps(part, present):
    """Fill missing frames for one body part.

    `part` contains that part's landmarks over time, and `present` says which
    frames were detected. Missing frames between detections are interpolated;
    frames before or after detections use the nearest detected frame. If the
    part was never detected, return zeros.
    """
    valid = np.flatnonzero(present)
    if valid.size == 0:
        return np.zeros_like(part)
    t = np.arange(len(part))
    hi = np.searchsorted(valid, t).clip(max=valid.size - 1)
    lo = (hi - 1).clip(min=0)
    a, b = valid[lo], valid[hi]
    w = np.clip((t - a) / np.maximum(b - a, 1), 0, 1)[:, None, None]
    return (part[a] * (1 - w) + part[b] * w).astype(np.float32)


def preprocess(seq):
    """Clean and normalize one raw clip.

    `seq` has shape (frames, 67 landmarks, 3 coordinates). This finds which of
    the pose and hand parts are present, centers and scales landmarks using the
    shoulders, clips extreme normalized values, and fills missing frames.
    Returns normalized landmarks with the same shape plus three detection flags
    per frame (pose, left hand, right hand).
    """
    seq = seq.astype(np.float32)
    present = np.stack([~np.isnan(seq[:, s:e, 0]).any(axis=1) for s, e in PARTS], axis=1)

    center, width = np.zeros(3, np.float32), 0.25
    if present[:, 0].any():
        pose = seq[present[:, 0]]
        left, right = pose[:, L_SHOULDER], pose[:, R_SHOULDER]
        center = np.median((left + right) / 2, axis=0)
        measured = float(np.median(np.linalg.norm((left - right)[:, :2], axis=1)))
        if measured > 1e-3:
            width = measured

    seq = np.clip((seq - center) / width, -10, 10)
    for i, (s, e) in enumerate(PARTS):
        seq[:, s:e] = _fill_gaps(seq[:, s:e], present[:, i])
    return seq, present.astype(np.float32)


def sample_indices(num_frames, n=NUM_FRAMES, train=False):
    """Choose `n` frame indexes spread across a clip.

    Evaluation uses the full clip. Training first chooses a random window that
    covers 80-100% of the clip, then samples evenly within that window. Rounding
    can make indexes repeat when a clip has fewer frames than `n`.
    """
    start, end = 0.0, num_frames - 1.0
    if train and num_frames > 1:
        keep = np.random.uniform(0.8, 1.0) * end
        start = np.random.uniform(0, end - keep)
        end = start + keep
    return np.round(np.linspace(start, end, n)).astype(int)


def _vary_signer(pos):
    """Apply stronger variations to simulate different signers and timing.

    This changes body scale, rotates and scales each hand around its wrist, and
    replaces some frame indexes with the previous frame to simulate brief
    repeated or dropped-frame effects. The number of frames stays the same.
    """
    pos = pos.copy()
    pos[..., 0] *= np.random.uniform(0.85, 1.15)
    pos[..., 1] *= np.random.uniform(0.85, 1.15)
    for s, e in PARTS[1:]:
        wrist = pos[:, s:s + 1].copy()
        rel = pos[:, s:e] - wrist
        angle = np.deg2rad(np.random.uniform(-15, 15))
        c, si = np.cos(angle), np.sin(angle)
        x, y = rel[..., 0].copy(), rel[..., 1].copy()
        rel[..., 0], rel[..., 1] = c * x - si * y, si * x + c * y
        pos[:, s:e] = wrist + rel * np.random.uniform(0.85, 1.15)
    idx = np.arange(len(pos))
    dropped = np.random.rand(len(pos)) < 0.1
    idx[dropped] = np.maximum(idx[dropped] - 1, 0)
    return pos[idx]


def augment(pos, present, strong=False):
    """Make a training example look slightly different without changing its label.

    Randomly mirrors the signer and detection flags, optionally applies stronger
    signer variations, then rotates, scales, and adds small noise to positions.
    Returns the changed positions and detection flags.
    """
    if np.random.rand() < 0.5:          # left- vs right-handed signer
        pos = pos[:, MIRROR].copy()
        pos[..., 0] *= -1
        present = present[:, [0, 2, 1]]
    if strong:
        pos = _vary_signer(pos)
    angle = np.deg2rad(np.random.uniform(-10, 10))
    c, s = np.cos(angle), np.sin(angle)
    x, y = pos[..., 0].copy(), pos[..., 1].copy()
    pos = pos.copy()
    pos[..., 0], pos[..., 1] = c * x - s * y, s * x + c * y
    pos *= np.random.uniform(0.85, 1.15)
    pos += np.random.normal(0, 0.01, pos.shape).astype(np.float32)
    return pos, present


def to_features(pos, present, train=False, feature_set="base", strong=False):
    """Turn a normalized clip into the fixed-size input for the model.

    Samples 48 frames, applies augmentation only for training, and combines
    flattened positions, frame-to-frame motion, and detection flags. With
    `feature_set="hand"`, it also adds hand-shape features. Returns a float32
    array shaped (48, 405) for base features or (48, 561) for hand features.
    """
    idx = sample_indices(len(pos), train=train)
    pos, present = pos[idx], present[idx]
    if train:
        pos, present = augment(pos, present, strong)
    motion = np.diff(pos, axis=0, prepend=pos[:1])
    parts = [pos.reshape(len(pos), -1), motion.reshape(len(pos), -1), present]
    if feature_set == "hand":
        parts += [hand_shape(pos[:, s:e]) for s, e in PARTS[1:]]
    return np.concatenate(parts, axis=1).astype(np.float32)


def read_manifest(data_root):
    """Read the clip metadata and words from `manifest.csv`.

    Returns the CSV rows and a word list ordered by numeric label. Raises
    `ValueError` if labels are not consecutive starting at zero.
    """
    with open(os.path.join(data_root, "manifest.csv")) as f:
        rows = list(csv.DictReader(f))
    words = {int(r["label"]): r["word"] for r in rows}
    if sorted(words) != list(range(len(words))):
        raise ValueError("manifest labels must be numbered 0..N-1")
    return rows, [words[i] for i in range(len(words))]


class SignDataset(Dataset):
    """A collection of clips for one split, such as train, validation, or test.

    Preprocessed clips stay in memory; each requested item is converted to
    features on demand, allowing training-time sampling and augmentation to vary.
    """

    def __init__(self, rows, data_root, split, train=False, limit=0, feature_set="base", strong=False):
        """Load and preprocess available keypoint files for the requested split.

        `rows` comes from the manifest. Missing keypoint files are skipped and
        counted in `self.missing`; `limit`, if nonzero, restricts the number of
        loaded clips. Feature and augmentation settings are saved for __getitem__.
        """
        self.train = train
        self.feature_set = feature_set
        self.strong = strong
        wanted = [r for r in rows if r["split"] == split]
        keypoints = os.path.join(data_root, "keypoints")
        paths = [(r, os.path.join(keypoints, r["clip_id"] + ".npy")) for r in wanted]
        paths = [(r, p) for r, p in paths if os.path.exists(p)]
        self.missing = len(wanted) - len(paths)
        if limit:
            paths = paths[:limit]

        with ThreadPoolExecutor(8) as pool:
            self.clips = list(pool.map(lambda item: preprocess(np.load(item[1])), paths))
        self.labels = [int(r["label"]) for r, _ in paths]
        self.clip_ids = [r["clip_id"] for r, _ in paths]

    def __len__(self):
        """Return the number of clips that were successfully loaded."""
        return len(self.clips)

    def __getitem__(self, i):
        """Return one clip as `(feature_tensor, integer_word_label)`.

        Training clips are sampled and augmented here, so requesting them again
        can produce a slightly different feature array.
        """
        pos, present = self.clips[i]
        x = to_features(pos, present, self.train, self.feature_set, self.strong)
        return torch.from_numpy(x), self.labels[i]

    def balanced_sampler(self):
        """Create a sampler that gives less frequent words more chances.

        Each clip's weight is the inverse of its word's clip count. Sampling is
        with replacement, so a clip can appear more than once in an epoch.
        """
        labels = torch.tensor(self.labels)
        counts = torch.bincount(labels).float()
        return WeightedRandomSampler(1.0 / counts[labels], len(labels), replacement=True)
