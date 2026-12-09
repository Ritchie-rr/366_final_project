"""Bidirectional LSTM for the 240-word model (the 6-phrase app still uses model.py)."""
import json
import os

import torch
import torch.nn as nn

from sign_data import FEATURE_DIM, feature_dim


class SignBiLSTM(nn.Module):
    """Classify a sequence of sign-language frame features into word labels.

    Each frame is first projected into a hidden representation. A bidirectional
    LSTM reads the sequence in both directions, then temporal pooling combines
    the frame representations before the classifier produces one score per word.
    """

    def __init__(self, num_classes, input_size=FEATURE_DIM, hidden_size=256,
                 num_layers=2, dropout=0.3, pooling="mean"):
        """Build the model layers.

        `num_classes` is the number of words to predict. `input_size` is the
        number of features in each frame (for example 405 or 561). `hidden_size`
        sets the embedding width and the number of LSTM units in each direction.
        `num_layers` controls LSTM depth; `dropout` sets dropout strength;
        `pooling` chooses `"mean"` or `"attention"` across time.
        """
        super().__init__()
        self.pooling = pooling

        # Project each frame's input features into hidden_size, then normalize them.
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
        """Turn a batch of clips into word-class scores (logits).

        `x` has shape (batch, frames, input_size). The embedding transforms each
        frame, the BiLSTM creates forward and backward representations, and
        pooling reduces the frame sequence to one vector per clip. The returned
        tensor has shape (batch, num_classes); it contains logits, not softmax
        probabilities.
        """
        out, _ = self.lstm(self.embed(x))

        if self.pooling == "attention":
            weights = torch.softmax(self.attention(out), dim=1)     # focus on the key frames
            return self.classifier((weights * out).sum(dim=1))
        return self.classifier(out.mean(dim=1))                     # average over the whole sign


def load_run(run_dir, num_classes, device):
    """Rebuild a trained model from a saved run directory.

    Reads the feature, dropout, and pooling settings from `results.json`, loads
    the weights from `best.pt`, and switches the model to evaluation mode.
    Returns the ready-to-use model and the feature-set name (`"base"` or
    `"hand"`), so callers can prepare inputs with matching dimensions.
    """
    with open(os.path.join(run_dir, "results.json")) as f:
        saved = json.load(f).get("args", {})
    feature_set = saved.get("features", "base")
    model = SignBiLSTM(num_classes, input_size=feature_dim(feature_set),
                       dropout=saved.get("dropout", 0.3),
                       pooling=saved.get("pooling", "mean")).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    model.eval()
    return model, feature_set