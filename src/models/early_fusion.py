"""Deep Early Fusion models.

1. Gated Early Fusion: gate over CF score and content score, where content score
   uses projected SBERT embeddings.
2. Deep Cross (lightweight DCN-style): cross layers over concatenated
   [user_cf, item_cf, sbert_item].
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


class GatedEarlyFusion(nn.Module if nn is not None else object):
    def __init__(self, cf_dim: int, content_dim: int, hidden: int = 64):
        super().__init__()
        self.user_proj = nn.Linear(cf_dim, hidden)
        self.item_proj = nn.Linear(cf_dim, hidden)
        self.content_proj = nn.Linear(content_dim, hidden)
        self.gate = nn.Sequential(
            nn.Linear(cf_dim * 2 + content_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.out = nn.Linear(hidden, 1)

    def forward(self, user_cf, item_cf, item_content):
        gate_in = torch.cat([user_cf, item_cf, item_content], dim=-1)
        g = self.gate(gate_in)
        cf_score = (self.user_proj(user_cf) * self.item_proj(item_cf)).sum(-1, keepdim=True)
        content_score = (self.user_proj(user_cf) * self.content_proj(item_content)).sum(-1, keepdim=True)
        score = g * cf_score + (1 - g) * content_score
        return score.squeeze(-1)


class CrossLayer(nn.Module if nn is not None else object):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Linear(dim, dim, bias=True)

    def forward(self, x0, xi):
        return x0 * self.w(xi) + xi


class DeepEarlyFusion(nn.Module if nn is not None else object):
    def __init__(self, in_dim: int, cross_layers: int = 3, hidden: int = 128):
        super().__init__()
        self.cross = nn.ModuleList([CrossLayer(in_dim) for _ in range(cross_layers)])
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        x0 = x
        xi = x
        for layer in self.cross:
            xi = layer(x0, xi)
        deep_out = self.deep(x)
        cross_out = xi.sum(-1, keepdim=True)
        return (cross_out + deep_out).squeeze(-1)


class EarlyFusionV3(nn.Module if nn is not None else object):
    """DCN early fusion trained in kaggle/account12_early_fusion_v3.

    Input is the unified feature vector (ALS/BPR/SBERT user+item embeddings,
    per-candidate z-scores, popularity and history scalars), so this class only
    holds the network. Feature layout lives in the serving pipeline.
    """

    def __init__(self, in_dim: int, cross_layers: int = 3, hidden: int = 512,
                 d1: int = 256, d2: int = 128):
        super().__init__()
        self.cross = nn.ModuleList([nn.Linear(in_dim, in_dim, bias=False)
                                    for _ in range(cross_layers)])
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, d1), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(d1, d2), nn.ReLU(),
            nn.Linear(d2, 1),
        )

    def forward(self, x):
        x0 = x
        xi = x
        for layer in self.cross:
            xi = x0 * torch.tanh(layer(xi)) + xi
        return (self.deep(x) + xi.mean(dim=-1, keepdim=True)).squeeze(-1)


class DeepCrossFusion(nn.Module if nn is not None else object):
    """DCN-style early fusion trained in the Kaggle deep-hybrid kernel."""

    def __init__(self, in_dim: int = 32 + 32 + SBERT_DIM, cross_layers: int = 3, hidden: int = 128):
        super().__init__()
        self.cross = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(cross_layers)])
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        x0 = x
        xi = x
        for layer in self.cross:
            xi = x0 * torch.sigmoid(layer(xi)) + xi
        deep_out = self.deep(x)
        cross_out = xi.mean(dim=-1, keepdim=True)
        return (cross_out + deep_out).squeeze(-1)
