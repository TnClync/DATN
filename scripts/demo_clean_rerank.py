"""Offline demo: 3-branch model (listwise_mlp_3b_sbert, model chot) + 2 baselines (ALS, SASRec).

Usage:
  python scripts/demo_clean_rerank.py --n 10
  python scripts/demo_clean_rerank.py --n 10 --model-2b   # demo 2-branch cu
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
    ap.add_argument("--model-2b", action="store_true", help="Dung model 2-branch listwise_mlp_10ep (demo cu)")
    ap.add_argument("--state", default="")
    ap.add_argument("--sbert", default=str(ROOT / "Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy"))
    ap.add_argument("--sas", default=str(ROOT / "Kaggle/outputs/sasrec_clean_test_scores_fp16.npy"))
    ap.add_argument("--als", default=str(ROOT / "Kaggle/outputs/als_clean_test_scores_fp16.npy"))
    ap.add_argument("--npz", default=str(ROOT / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz"))
    args = ap.parse_args()

    if args.model_2b:
        state = args.state or str(ROOT / "model_demo/listwise_mlp_10ep.pt")
        model_name = "listwise_mlp_10ep (2-branch, demo cu)"
        use_sbert = False
    else:
        state = args.state or str(ROOT / "Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt")
        model_name = "listwise_mlp_3b_sbert (3-branch, model chon trong bao cao)"
        use_sbert = True

    sas = np.load(args.sas, mmap_mode="r")
    als = np.load(args.als, mmap_mode="r")
    n = min(args.n, len(sas))
    hist = _load_hist(Path(args.npz), n)
    model = load_listwise_reranker(state)
    sb = np.asarray(np.load(args.sbert, mmap_mode="r")[:n], dtype=np.float32) if use_sbert else None

    sas_s = np.asarray(sas[:n], dtype=np.float32)
    als_s = np.asarray(als[:n], dtype=np.float32)
    rerank = score_candidates(model, sas_s, als_s, hist_len=hist, sbert_scores=sb)

    print(f"Demo model: {model_name} | Baselines: ALS, SASRec")
    hits = {"ALS": 0, "SASRec": 0, model_name: 0}
    for i in range(n):
        # candidate 0 is ground truth in this eval format
        r_sas = int((sas_s[i, 1:] > sas_s[i, 0]).sum())
        r_als = int((als_s[i, 1:] > als_s[i, 0]).sum())
        r_demo = int((rerank[i, 1:] > rerank[i, 0]).sum())
        row = {
            "row": i,
            "gt_rank_sasrec": r_sas,
            "gt_rank_als": r_als,
            "gt_rank_demo_model": r_demo,
            "hit@10_sasrec": r_sas < 10,
            "hit@10_als": r_als < 10,
            "hit@10_demo_model": r_demo < 10,
        }
        hits["SASRec"] += int(row["hit@10_sasrec"])
        hits["ALS"] += int(row["hit@10_als"])
        hits[model_name] += int(row["hit@10_demo_model"])
        print(json.dumps(row, ensure_ascii=False))
    print(json.dumps({"summary_n": n, "hit@10_counts": hits}, ensure_ascii=False))


if __name__ == "__main__":
    main()
