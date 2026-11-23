"""Bidirectional LSTM for the 240-word model (the 6-phrase app still uses model.py)."""
import torch.nn as nn

from sign_data import FEATURE_DIM


class SignBiLSTM(nn.Module):
    def __init__(self, num_classes, input_size=FEATURE_DIM, hidden_size=256,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size * 2, num_classes))

    def forward(self, x):
        out, _ = self.lstm(self.embed(x))
        return self.classifier(out.mean(dim=1))     # average over the whole sign
