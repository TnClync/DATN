"""Collaborative Filtering with the `implicit` library (ALS, BPR).

Provides training helpers and factor persistence (float16 + memory-map friendly).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix

try:
    from implicit.als import AlternatingLeastSquares
    from implicit.bpr import BayesianPersonalizedRanking
except Exception:  # pragma: no cover
    AlternatingLeastSquares = None
    BayesianPersonalizedRanking = None

from ..config import FACTORS_DIR, CF_FACTORS


CFModelName = Literal["als", "bpr"]


def make_model(name: CFModelName, factors: int = CF_FACTORS, iterations: int = 15,
               regularization: float = 0.01, learning_rate: float = 0.05, num_threads: int = 0):
    if name == "als":
        return AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            num_threads=num_threads or 4,
            use_gpu=False,
        )
    if name == "bpr":
        return BayesianPersonalizedRanking(
            factors=factors,
            learning_rate=learning_rate,
            regularization=regularization,
            iterations=iterations,
            num_threads=num_threads or 4,
        )
    raise ValueError(name)


def train_cf(
    user_items: csr_matrix,
    name: CFModelName = "als",
    factors: int = CF_FACTORS,
    iterations: int = 15,
    regularization: float = 0.01,
    learning_rate: float = 0.05,
    num_threads: int = 0,
):
    """Train an implicit CF model. Returns (model, user_factors, item_factors)."""
    model = make_model(name, factors, iterations, regularization, learning_rate, num_threads)
    # implicit expects (users x items) for fit
    model.fit(user_items)
    # factors: model.user_factors (users x factors), model.item_factors (items x factors)
    uf = np.asarray(model.user_factors, dtype=np.float32)
    itf = np.asarray(model.item_factors, dtype=np.float32)
    return model, uf, itf


def save_factors(name: str, user_factors: np.ndarray, item_factors: np.ndarray,
                 out_dir: Path = FACTORS_DIR, meta: dict | None = None) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    uf16 = user_factors.astype(np.float16)
    itf16 = item_factors.astype(np.float16)
    uf_path = out_dir / f"{name}_user_factors_f16.npy"
    it_path = out_dir / f"{name}_item_factors_f16.npy"
    np.save(uf_path, uf16)
    np.save(it_path, itf16)
    # also save float32 for training-time use
    np.save(out_dir / f"{name}_user_factors_f32.npy", user_factors.astype(np.float32))
    np.save(out_dir / f"{name}_item_factors_f32.npy", item_factors.astype(np.float32))
    meta = meta or {}
    meta.update({"model": name, "shape_user": list(user_factors.shape),
                 "shape_item": list(item_factors.shape), "dtype": "float16"})
    with open(out_dir / f"{name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return {"user_f16": str(uf_path), "item_f16": str(it_path)}


def load_factors(name: str, dtype: str = "float16", mmap: bool = False,
                 out_dir: Path = FACTORS_DIR):
    suffix = "f16" if dtype == "float16" else "f32"
    np_dtype = np.float16 if dtype == "float16" else np.float32
    uf_path = out_dir / f"{name}_user_factors_{suffix}.npy"
    it_path = out_dir / f"{name}_item_factors_{suffix}.npy"
    mm = "r" if mmap else None
    uf = np.load(uf_path, mmap_mode=mm).astype(np.float32) if not mmap else np.load(uf_path, mmap_mode=mm)
    it = np.load(it_path, mmap_mode=None)
    # return as float32 arrays for computation convenience (item small)
    return np.asarray(uf, dtype=np.float32), np.asarray(it, dtype=np.float32)


def cf_scores(user_factors: np.ndarray, item_factors: np.ndarray,
              user_idx: int, item_idxs: np.ndarray) -> np.ndarray:
    u = user_factors[user_idx]
    return item_factors[item_idxs] @ u


def topk_cf(user_factors, item_factors, user_idx, k=100, exclude: set[int] | None = None):
    scores = item_factors @ user_factors[user_idx]
    if exclude:
        for it in exclude:
            if 0 <= it < len(scores):
                scores[it] = -np.inf
    idx = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist(), scores[idx].tolist()
