"""Light Gated Late Fusion: a tiny MLP predicts dynamic alpha combining CF and SBERT.

Architecture:
  gate_input = [cf_score, sbert_score, user_activity, item_popularity]
  alpha = sigmoid(MLP(gate_input))
  final = alpha * cf_score + (1-alpha) * sbert_score
"""
from __future__ import annotations

import numpy as np

from ..config import SBERT_DIM

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None


class LightGate(nn.Module if nn is not None else object):
    def __init__(self, in_dim: int = 4, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def make_gate(in_dim: int = 4, hidden: int = 16):
    return LightGate(in_dim, hidden)


def predict_alpha(model, features: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        t = torch.tensor(features, dtype=torch.float32, device=device)
        a = model(t).cpu().numpy().reshape(-1)
    return a


def fuse(cf_scores: np.ndarray, sbert_scores: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    return alphas * cf_scores + (1.0 - alphas) * sbert_scores


class AdaptiveLightGate(nn.Module if nn is not None else object):
    """Gate trained in the Kaggle deep-hybrid kernel.

    Input features = [user_cf (32), item_cf (32), item_sbert (768)].
    Output = alpha * cf_score + (1 - alpha) * sbert_score.
    """

    def __init__(self, in_features: int = 32 + 32 + SBERT_DIM, hidden: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, u_cf, i_cf, i_sbert, cf_score, sbert_score):
        feat = torch.cat([u_cf, i_cf, i_sbert], dim=-1)
        alpha = self.gate_net(feat).squeeze(-1)
        return alpha * cf_score + (1.0 - alpha) * sbert_score, alpha
