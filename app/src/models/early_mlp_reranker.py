"""Reranker models (ALS+SASRec, Books+Electronics 1+100).

Demo model: listwise_mlp_10ep (best NDCG@10).
Baselines: ALS, SASRec.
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


class ListwiseMLPReranker(nn.Module if nn is not None else object):
    def __init__(self, in_dim: int = 9):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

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


def _norm_rows(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "zscore":
        return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)
    if mode == "rank":
        return np.argsort(np.argsort(x, axis=1), axis=1).astype(np.float32) / max(1, x.shape[1] - 1)
    if mode == "rrf60":
        return 1.0 / (61.0 + np.argsort(np.argsort(-x, axis=1), axis=1).astype(np.float32))
    raise ValueError(mode)


def build_features_9(sas_scores: np.ndarray, als_scores: np.ndarray, hist_len: np.ndarray | None = None) -> np.ndarray:
    """9-feature input for listwise/LGBM: z, rank, rrf60, gap, product, log(hist)."""
    sb = np.asarray(sas_scores, dtype=np.float32)
    ab = np.asarray(als_scores, dtype=np.float32)
    sz, az = _norm_rows(sb, "zscore"), _norm_rows(ab, "zscore")
    sr, ar = _norm_rows(sb, "rank"), _norm_rows(ab, "rank")
    rs, ra = _norm_rows(sb, "rrf60"), _norm_rows(ab, "rrf60")
    h = np.zeros(sb.shape[0], dtype=np.float32) if hist_len is None else np.asarray(hist_len, dtype=np.float32)
    h_feat = np.broadcast_to(np.log1p(np.maximum(h, 0))[:, None, None].astype(np.float32), sb.shape + (1,))
    gap = (sr - ar)[..., None]
    prod = (sr * ar)[..., None]
    return np.concatenate([sz[..., None], az[..., None], sr[..., None], ar[..., None], rs[..., None], ra[..., None], gap, prod, h_feat], axis=-1)


def build_features_14(sas_scores: np.ndarray, als_scores: np.ndarray, sbert_scores: np.ndarray, hist_len: np.ndarray | None = None) -> np.ndarray:
    """14-feature input for 3-branch listwise (+SBERT): sz,az,sr,ar,srrf,arrf,gap,prod,hl,bz,br,brrf,sr-br,ar-br."""
    sb = np.asarray(sas_scores, dtype=np.float32)
    ab = np.asarray(als_scores, dtype=np.float32)
    bb = np.asarray(sbert_scores, dtype=np.float32)
    sz, az = _norm_rows(sb, "zscore"), _norm_rows(ab, "zscore")
    sr, ar = _norm_rows(sb, "rank"), _norm_rows(ab, "rank")
    srrf, arrf = _norm_rows(sb, "rrf60"), _norm_rows(ab, "rrf60")
    bz, br, brrf = _norm_rows(bb, "zscore"), _norm_rows(bb, "rank"), _norm_rows(bb, "rrf60")
    h = np.zeros(sb.shape[0], dtype=np.float32) if hist_len is None else np.asarray(hist_len, dtype=np.float32)
    hl = np.broadcast_to(np.log1p(np.maximum(h, 0))[:, None, None].astype(np.float32), sb.shape + (1,))
    gap = (sr - ar)[..., None]
    prod = (sr * ar)[..., None]
    return np.concatenate([sz[..., None], az[..., None], sr[..., None], ar[..., None], srrf[..., None], arrf[..., None], gap, prod, hl, bz[..., None], br[..., None], brrf[..., None], (sr - br)[..., None], (ar - br)[..., None]], axis=-1)


def load_early_mlp_reranker(state_path: str | Path, device: str = "cpu"):
    if torch is None:
        raise RuntimeError("torch is required")
    model = EarlyMLPReranker()
    model.load_state_dict(torch.load(Path(state_path), map_location=device))
    model.eval()
    return model


def load_listwise_reranker(state_path: str | Path, device: str = "cpu"):
    if torch is None:
        raise RuntimeError("torch is required")
    sd = torch.load(Path(state_path), map_location=device)
    # infer input dim from first Linear weight
    w0 = sd.get("net.0.weight", sd.get("0.weight"))
    in_dim = int(w0.shape[1]) if w0 is not None else 9
    model = ListwiseMLPReranker(in_dim=in_dim)
    # support both wrapped (net.0.*) and raw Sequential (0.*) keys
    if any(k.startswith("net.") for k in sd):
        model.load_state_dict(sd)
    else:
        model.net.load_state_dict(sd)
    model.eval()
    return model


def score_candidates(model, sas_scores: np.ndarray, als_scores: np.ndarray, device: str = "cpu", hist_len: np.ndarray | None = None, sbert_scores: np.ndarray | None = None) -> np.ndarray:
    """Return reranked scores [B, C]. Higher is better."""
    in_dim = next(model.parameters()).shape[1]
    if in_dim == 14:
        if sbert_scores is None:
            raise ValueError("sbert_scores required for 14-feature model")
        feats = build_features_14(sas_scores, als_scores, sbert_scores, hist_len)
    elif in_dim == 9:
        feats = build_features_9(sas_scores, als_scores, hist_len)
    else:
        feats = build_features_6(sas_scores, als_scores)
    with torch.inference_mode():
        x = torch.from_numpy(feats).to(device)
        return model(x).detach().cpu().numpy()
