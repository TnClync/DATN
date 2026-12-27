"""Realtime serving for the listwise reranker (ALS + SASRec [+ SBERT]).

Prefers the 3-branch model `listwise_mlp_3b_sbert` (14 features) when SBERT item
embeddings are available locally; falls back to 2-branch `listwise_mlp_10ep`.

Data sources (local artifacts):
  - ALS item factors: Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy
  - SASRec checkpoint: Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt
  - Prepped npz: Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz
  - Reranker state: model_demo/listwise_mlp_10ep.pt (2b) or
    Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt (3b)
  - SBERT embeddings (optional, enables 3b): artifacts/sbert/sbert_item_embeddings_f16.npy
"""
from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import numpy as np

from ..models.early_mlp_reranker import load_listwise_reranker, score_candidates

ROOT = Path(__file__).resolve().parents[3]
MODEL_2B = ROOT / "model_demo/listwise_mlp_10ep.pt"
MODEL_3B = ROOT / "Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt"
# Data sources
ALS_ITEM = ROOT / "Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy"
SAS_CKPT = ROOT / "Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt"
SAS_NPZ = ROOT / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz"
SBERT_EMB = [
    ROOT / "artifacts/sbert/sbert_item_embeddings_f16.npy",
    ROOT / "app/artifacts_combined/sbert_item_embeddings_f16.npy",
]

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

        self.sbert_emb = None
        for p in SBERT_EMB:
            if p.exists():
                emb = np.load(p, mmap_mode="r")
                # accept only embeddings aligned to this item index space
                if len(emb) in (self.num_items, self.num_items + 1) and emb.shape[1] in (384, 768):
                    self.sbert_emb = emb
                    break
        use_3b = self.sbert_emb is not None and MODEL_3B.exists()
        model_path = MODEL_3B if use_3b else MODEL_2B
        self.mlp = load_listwise_reranker(model_path)
        self.model_name = "listwise_mlp_3b_sbert" if use_3b else "listwise_mlp_10ep"
        branch = "3-branch ALS+SASRec+SBERT" if use_3b else "2-branch ALS+SASRec (SBERT embedding missing/misaligned)"
        self.status = f"{self.model_name} loaded ({branch})"

    def mostpop(self, k: int, exclude: set[int]) -> list[int]:
        out = [int(i) + 1 for i in self.popular if int(i) + 1 not in exclude]
        if len(out) < k:
            out += [i for i in range(1, min(self.num_items, k + len(exclude)) + 1) if i not in exclude and i not in out]
        return out[:k]

    def recommend(self, history: list[int] | None, k: int,
                  min_interactions: int = 5) -> tuple[list[int], str]:
        hist = list(dict.fromkeys(int(i) for i in (history or []) if 1 <= int(i) <= self.num_items))
        if len(hist) < min_interactions:
            return self.mostpop(k, set(hist)), "mostpop"
        if self.item_factors is None:
            return self.mostpop(k, set(hist)), "mostpop"

        rows = np.asarray(hist[-self.seq_len:], dtype=np.int64)  # 1-based item ids
        idx = rows - 1  # 0-based into factor/embedding arrays
        items = np.asarray(self.item_factors, dtype=np.float32)
        user_vec = items[idx].mean(axis=0).astype(np.float32)

        all_scores = items @ user_vec
        all_scores[idx] = -np.inf
        pool = min(max(k * 6, 200), 600)
        cand = np.argpartition(-all_scores, min(pool, len(all_scores) - 1))[:pool]
        cand = cand[np.argsort(-all_scores[cand])]  # 0-based indices

        seq = np.zeros((1, self.seq_len), dtype=np.int64)
        seq[0, -len(rows):] = rows  # 1-based item ids for SASRec
        cand_t = self.torch.from_numpy((cand + 1).astype(np.int64)[None, :])
        with self.torch.inference_mode():
            sas = self.sas("score", self.torch.from_numpy(seq), candidates=cand_t).numpy()
        als = np.asarray(items[cand] @ user_vec, dtype=np.float32)[None, :]

        sbert = None
        if self.sbert_emb is not None:
            sb = self.sbert_emb
            # rows are 1-based ids; cand are 0-based indices. embedding is 0-based (930677 rows).
            idx_rows = rows - 1 if len(sb) == self.num_items else rows
            idx_cand = cand if len(sb) == self.num_items else cand + 1
            if idx_rows.max() < len(sb) and idx_cand.max() < len(sb) and idx_rows.min() >= 0:
                u_sb = np.asarray(sb[idx_rows], dtype=np.float32).mean(axis=0)
                n = np.linalg.norm(u_sb)
                if n > 1e-6:
                    u_sb = u_sb / n
                sbert = np.asarray(np.asarray(sb[idx_cand], dtype=np.float32) @ u_sb, dtype=np.float32)[None, :]

        try:
            rerank = score_candidates(self.mlp, sas.astype(np.float32), als,
                                      hist_len=np.asarray([len(hist)], dtype=np.float32),
                                      sbert_scores=sbert)[0]
        except ValueError:
            # model/feature mismatch: fall back to 2-branch scoring
            rerank = score_candidates(self.mlp, sas.astype(np.float32), als,
                                      hist_len=np.asarray([len(hist)], dtype=np.float32))[0]
        top = np.argsort(-rerank)[:k]
        return [int(cand[i]) + 1 for i in top], "listwise"


def get_listwise_service() -> ListwiseService:
    global _SERVICE
    if _SERVICE is None:
        with _LOCK:
            if _SERVICE is None:
                _SERVICE = ListwiseService()
    return _SERVICE
