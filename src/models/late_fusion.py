"""Late Fusion: combine CF score and SBERT (content) score.

Classic: weighted sum of min-max normalized scores.
Learned (Light Gate): small MLP predicts alpha per (user,item).
"""
from __future__ import annotations

import numpy as np


def minmax_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-8:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def classic_late_fusion(cf_scores: np.ndarray, sbert_scores: np.ndarray,
                        alpha: float = 0.6, beta: float = 0.4) -> np.ndarray:
    cf_n = minmax_normalize(cf_scores)
    sb_n = minmax_normalize(sbert_scores)
    return alpha * cf_n + beta * sb_n


def normalize_scores_dict(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return scores
    vals = np.array(list(scores.values()), dtype=np.float32)
    mn, mx = vals.min(), vals.max()
    if mx - mn < 1e-8:
        return {k: 0.0 for k in scores}
    return {k: float((v - mn) / (mx - mn)) for k, v in scores.items()}
