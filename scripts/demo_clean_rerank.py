"""Offline demo: 1 demo model (listwise_mlp_10ep, best NDCG@10) + 2 baselines (ALS, SASRec).

Usage:
  python scripts/demo_clean_rerank.py --n 10
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app" / "src"))

from models.early_mlp_reranker import load_listwise_reranker, score_candidates  # type: ignore


def _load_hist(npz_path: Path, n: int) -> np.ndarray | None:
    if not npz_path.exists():
        return None
    z = np.load(npz_path)
    users = z["eval_users"][:n]
    tr_off, va_off = z["tr_off"], z["va_off"]
    return np.array([int(tr_off[u + 1] - tr_off[u]) + int(va_off[u + 1] - va_off[u]) for u in users], dtype=np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--state", default=str(ROOT / "model_demo/listwise_mlp_10ep.pt"))
    ap.add_argument("--sas", default=str(ROOT / "Kaggle/outputs/sasrec_clean_test_scores_fp16.npy"))
    ap.add_argument("--als", default=str(ROOT / "Kaggle/outputs/als_clean_test_scores_fp16.npy"))
    ap.add_argument("--npz", default=str(ROOT / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz"))
    args = ap.parse_args()

    sas = np.load(args.sas, mmap_mode="r")
    als = np.load(args.als, mmap_mode="r")
    n = min(args.n, len(sas))
    hist = _load_hist(Path(args.npz), n)
    model = load_listwise_reranker(args.state)

    sas_s = np.asarray(sas[:n], dtype=np.float32)
    als_s = np.asarray(als[:n], dtype=np.float32)
    rerank = score_candidates(model, sas_s, als_s, hist_len=hist)

    print("Demo model: listwise_mlp_10ep (best NDCG@10) | Baselines: ALS, SASRec")
    hits = {"ALS": 0, "SASRec": 0, "listwise_mlp_10ep": 0}
    for i in range(n):
        # candidate 0 is ground truth in this eval format
        r_sas = int((sas_s[i, 1:] > sas_s[i, 0]).sum())
        r_als = int((als_s[i, 1:] > als_s[i, 0]).sum())
        r_demo = int((rerank[i, 1:] > rerank[i, 0]).sum())
        row = {
            "row": i,
            "gt_rank_sasrec": r_sas,
            "gt_rank_als": r_als,
            "gt_rank_listwise_demo": r_demo,
            "hit@10_sasrec": r_sas < 10,
            "hit@10_als": r_als < 10,
            "hit@10_listwise_demo": r_demo < 10,
        }
        hits["SASRec"] += int(row["hit@10_sasrec"])
        hits["ALS"] += int(row["hit@10_als"])
        hits["listwise_mlp_10ep"] += int(row["hit@10_listwise_demo"])
        print(json.dumps(row, ensure_ascii=False))
    print(json.dumps({"summary_n": n, "hit@10_counts": hits}, ensure_ascii=False))


if __name__ == "__main__":
    main()
