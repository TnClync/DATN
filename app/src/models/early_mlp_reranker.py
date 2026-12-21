"""Early-MLP reranker (ALS+SASRec, 6 features).

Chosen model for Books+Electronics 1+100. Trained on full val, scored on full test once.
Artifacts: model_demo/early_mlp_state.pt
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


class EarlyMLPReranker(nn.Module if nn is not None else object):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_features_6(sas_scores: np.ndarray, als_scores: np.ndarray) -> np.ndarray:
    """sas_scores/als_scores: [B, C] float. Returns [B, C, 6] float32."""
    s = np.asarray(sas_scores, dtype=np.float32)
    a = np.asarray(als_scores, dtype=np.float32)
    sz = (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), 1e-6)
    az = (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-6)
    d = max(1, s.shape[1] - 1)
    sr = np.argsort(np.argsort(s, axis=1), axis=1).astype(np.float32) / d
    ar = np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float32) / d
    return np.stack([sz, az, sr, ar, sr - ar, sr * ar], axis=-1)


def load_early_mlp_reranker(state_path: str | Path, device: str = "cpu"):
    if torch is None:
        raise RuntimeError("torch is required for early_mlp_reranker")
    model = EarlyMLPReranker()
    sd = torch.load(Path(state_path), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model


def score_candidates(model, sas_scores: np.ndarray, als_scores: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Return reranked scores [B, C]. Higher is better."""
    feats = build_features_6(sas_scores, als_scores)
    with torch.inference_mode():
        x = torch.from_numpy(feats).to(device)
        return model(x).detach().cpu().numpy()
