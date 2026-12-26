"""Realtime serving for the 2-branch listwise reranker (ALS + SASRec).

This serves `listwise_mlp_10ep` (9 features, 705 params) for interactive requests.
The offline selected model is `listwise_mlp_3b_sbert` (14 features, +SBERT), but
that model needs precomputed SBERT candidate scores and is served via /demo/clean.

Data sources (local artifacts):
  - ALS item factors: Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy
  - SASRec checkpoint: Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt
  - Prepped npz: Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz
  - Reranker state: model_demo/listwise_mlp_10ep.pt
"""
from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import numpy as np

from ..models.early_mlp_reranker import load_listwise_reranker, score_candidates

ROOT = Path(__file__).resolve().parents[3]
MODEL_NAME = "listwise_mlp_10ep"
MODEL_ROLE = "realtime_2branch"
# Data sources
ALS_ITEM = ROOT / "Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy"
SAS_CKPT = ROOT / "Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt"
SAS_NPZ = ROOT / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz"
MLP_STATE = ROOT / "model_demo/listwise_mlp_10ep.pt"

_LOCK = threading.Lock()
_SERVICE = None


def _sasrec_class():
    script = ROOT / "Kaggle/outputs/score_sasrec_clean.py"
    spec = importlib.util.spec_from_file_location("datn_sasrec_clean", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.SASRec


class ListwiseService:
    def __init__(self):
        import torch

        self.torch = torch
        self.item_factors = np.load(ALS_ITEM, mmap_mode="r")
        z = np.load(SAS_NPZ)
        self.num_items = int(z["num_items"][0])
        self.popular = np.argsort(-np.linalg.norm(np.asarray(self.item_factors, dtype=np.float32), axis=1))[:2000]
        ck = torch.load(SAS_CKPT, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        SASRec = _sasrec_class()
        self.sas = SASRec(self.num_items, cfg["d_model"], cfg["seq_len"],
                          cfg["num_blocks"], cfg["num_heads"], cfg["dropout"])
        self.sas.load_state_dict(ck["model_state_dict"])
        self.sas.eval()
        self.seq_len = int(cfg["seq_len"])
        self.mlp = load_listwise_reranker(MLP_STATE)
        self.model_name = MODEL_NAME
        self.status = f"{MODEL_NAME} loaded ({MODEL_ROLE}, ALS aligned + SASRec 1head)"

    def mostpop(self, k: int, exclude: set[int]) -> list[int]:
        out = [int(i) for i in self.popular if int(i) not in exclude]
        if len(out) < k:
            out += [i for i in range(min(self.num_items, k + len(exclude))) if i not in exclude and i not in out]
        return out[:k]

    def recommend(self, history: list[int] | None, k: int,
                  min_interactions: int = 5) -> tuple[list[int], str]:
        hist = list(dict.fromkeys(int(i) for i in (history or []) if 0 <= int(i) < self.num_items))
        if len(hist) < min_interactions:
            return self.mostpop(k, set(hist)), "mostpop"
        if self.item_factors is None:
            return self.mostpop(k, set(hist)), "mostpop"

        rows = np.asarray(hist[-self.seq_len:], dtype=np.int64)
        items = np.asarray(self.item_factors, dtype=np.float32)
        user_vec = items[rows].mean(axis=0).astype(np.float32)

        all_scores = items @ user_vec
        all_scores[rows] = -np.inf
        pool = min(max(k * 6, 200), 600)
        cand = np.argpartition(-all_scores, min(pool, len(all_scores) - 1))[:pool]
        cand = cand[np.argsort(-all_scores[cand])]

        seq = np.zeros((1, self.seq_len), dtype=np.int64)
        seq[0, -len(rows):] = rows + 1  # SASRec uses 1-based compact item ids
        cand_t = self.torch.from_numpy((cand + 1).astype(np.int64)[None, :])
        with self.torch.inference_mode():
            sas = self.sas("score", self.torch.from_numpy(seq), candidates=cand_t).numpy()
        als = np.asarray(items[cand] @ user_vec, dtype=np.float32)[None, :]
        rerank = score_candidates(self.mlp, sas.astype(np.float32), als,
                                  hist_len=np.asarray([len(hist)], dtype=np.float32))[0]
        top = np.argsort(-rerank)[:k]
        return [int(cand[i]) for i in top], "listwise"


def get_listwise_service() -> ListwiseService:
    global _SERVICE
    if _SERVICE is None:
        with _LOCK:
            if _SERVICE is None:
                _SERVICE = ListwiseService()
    return _SERVICE
