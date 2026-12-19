"""Neural heads for deep hybrid models that use LightGCN graph factors.

- GraphLightGate: same architecture as AdaptiveLightGate but scored with graph factors
- TwoTower: user tower (graph_user) + item tower (graph_item + SBERT)
- TransformerFusion: self-attention over candidates (graph_user, graph_item, SBERT)
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None


class GraphLightGate(nn.Module if nn is not None else object):
    """Same gate architecture as AdaptiveLightGate (832->128->64->1)."""
    def __init__(self, in_features: int = 32 + 32 + 768, hidden: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1), nn.Sigmoid(),
        )

    def forward(self, u_cf, i_cf, i_sbert, cf_score, sbert_score):
        feat = torch.cat([u_cf, i_cf, i_sbert], dim=-1)
        alpha = self.gate_net(feat).squeeze(-1)
        return alpha * cf_score + (1.0 - alpha) * sbert_score, alpha


class UserTower(nn.Module if nn is not None else object):
    def __init__(self, in_dim: int = 32, hidden: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ItemTower(nn.Module if nn is not None else object):
    def __init__(self, in_dim: int = 32 + 768, hidden: int = 256, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class TransformerFusion(nn.Module if nn is not None else object):
    def __init__(self, in_dim: int = 32 + 32 + 768, d_model: int = 128,
                 nhead: int = 4, nlayers: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.proj(x)
        h = self.encoder(h)
        return self.head(h).squeeze(-1)