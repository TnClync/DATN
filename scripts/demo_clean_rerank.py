"""Offline demo for clean reranker (ALS+SASRec, Books+Electronics 1+100).

Usage:
  python scripts/demo_clean_rerank.py --n 5

Needs local score arrays + model state (see model_clean/README.md).
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app" / "src"))

from models.clean_reranker import load_clean_reranker, score_candidates  # type: ignore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--state", default=str(ROOT / "model_clean/early_mlp_clean_state.pt"))
    ap.add_argument("--sas", default=str(ROOT / "Kaggle/outputs/sasrec_clean_test_scores_fp16.npy"))
    ap.add_argument("--als", default=str(ROOT / "Kaggle/outputs/als_clean_test_scores_fp16.npy"))
    args = ap.parse_args()

    sas = np.load(args.sas, mmap_mode="r")
    als = np.load(args.als, mmap_mode="r")
    n = min(args.n, len(sas))
    model = load_clean_reranker(args.state)

    sas_s = np.asarray(sas[:n], dtype=np.float32)
    als_s = np.asarray(als[:n], dtype=np.float32)
    rerank = score_candidates(model, sas_s, als_s)

    for i in range(n):
        # candidate 0 is ground truth in this eval format
        base_rank_sas = int((sas_s[i, 1:] > sas_s[i, 0]).sum())
        base_rank_als = int((als_s[i, 1:] > als_s[i, 0]).sum())
        new_rank = int((rerank[i, 1:] > rerank[i, 0]).sum())
        print(json.dumps({
            "row": i,
            "gt_rank_sasrec": base_rank_sas,
            "gt_rank_als": base_rank_als,
            "gt_rank_early_mlp_clean": new_rank,
            "hit@10_sasrec": base_rank_sas < 10,
            "hit@10_als": base_rank_als < 10,
            "hit@10_early_mlp_clean": new_rank < 10,
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
