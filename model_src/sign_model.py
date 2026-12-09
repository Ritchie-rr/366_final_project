"""Bidirectional LSTM for the 240-word model (the 6-phrase app still uses model.py)."""
import json
import os

import torch
import torch.nn as nn

from sign_data import FEATURE_DIM, feature_dim


class SignBiLSTM(nn.Module):
    def __init__(self, num_classes, input_size=FEATURE_DIM, hidden_size=256,
                 num_layers=2, dropout=0.3, pooling="mean"):
        super().__init__()
        self.pooling = pooling

        # Compresses 561 features (coords, motion, hand angles) and uses LayerNorm
        # so feature scales stay consistent regardless of batch size (works at B=1 live).
        self.embed = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # (B, 48, 256) -> (B, 48, 512)
        # Forward LSTM reads frame 1 -> 48; backward LSTM reads frame 48 -> 1.
        # Concatenating both directions gives 256 + 256 = 512 features per frame,
        # with dropout=0.3 applied between LSTM layers 1 and 2.

        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        # (B, 48, 512) -> (B, 48, 1) frame scores
        # Learns an importance score for each frame so the model focuses on the
        # active sign stroke instead of idle setup/drop frames at the edges.
        if pooling == "attention":
            self.attention = nn.Sequential(nn.Linear(hidden_size * 2, 128), nn.Tanh(), nn.Linear(128, 1))
        
        # final linear head
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size * 2, num_classes))

    def forward(self, x):
        # Embed frames and run forward + backward LSTM across all 48 timesteps
        out, _ = self.lstm(self.embed(x))

        # collapse 48 timesteps into a single clip vector
        if self.pooling == "attention":
            weights = torch.softmax(self.attention(out), dim=1)     # focus on the key frames
            return self.classifier((weights * out).sum(dim=1))
        return self.classifier(out.mean(dim=1))                     # average over the whole sign


def load_run(run_dir, num_classes, device):
    """Rebuild a saved model with its training settings. Returns (model, feature_set)."""
    with open(os.path.join(run_dir, "results.json")) as f:
        saved = json.load(f).get("args", {})
    feature_set = saved.get("features", "base")
    model = SignBiLSTM(num_classes, input_size=feature_dim(feature_set),
                       dropout=saved.get("dropout", 0.3),
                       pooling=saved.get("pooling", "mean")).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    model.eval()
    return model, feature_setg