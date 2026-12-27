#!/usr/bin/env python3
"""Download all demo data & model artifacts from Hugging Face (no Kaggle auth needed).

Usage:
  python scripts/download_demo_data.py
  python scripts/download_demo_data.py --include-bpr   # optional: also download BPR clean artifacts

Source:
  https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "Clync/datn-deep-hybrid-recommender-data"

# (path_in_hf_repo, local_destination, required)
HF_DEMO_FILES = [
    # 1) Metadata DB & SBERT item embeddings (realtime demo + UI)
    ("artifacts/item_metadata.db", ROOT / "app/artifacts_combined/item_metadata.db", True),
    ("artifacts/user_history.db", ROOT / "app/artifacts_combined/user_history.db", False),
    ("artifacts/sbert/sbert_item_embeddings_f16.npy", ROOT / "artifacts/sbert/sbert_item_embeddings_f16.npy", True),
    # 2) Prepped split & shared candidate matrix (1+100, seed 2027)
    ("models/01_data_prep/prepped_Books_Electronics_m0.npz", ROOT / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz", True),
    ("models/01_data_prep/sasrec_clean_test_cands_i32.npy", ROOT / "Kaggle/outputs/sasrec_clean_test_cands_i32.npy", True),
    # 3) Offline /demo/clean precomputed scores (ALS + SASRec + SBERT)
    ("models/02_als/als_clean_test_scores_fp16.npy", ROOT / "Kaggle/outputs/als_clean_test_scores_fp16.npy", True),
    ("models/03_sasrec/sasrec_clean_test_scores_fp16.npy", ROOT / "Kaggle/outputs/sasrec_clean_test_scores_fp16.npy", True),
    ("models/05_sbert/sbert_test_scores_fp16.npy", ROOT / "Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy", True),
    # 4) Realtime /recommend base model weights
    ("models/02_als/als_item_factors_aligned.npy", ROOT / "Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy", True),
    ("models/03_sasrec/best_sasrec_Books_Electronics_1plus100_full.pt", ROOT / "Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt", True),
    # 5) Selected 3-branch fusion reranker (ALS + SASRec + SBERT)
    ("artifacts/sbert_fusion_suite/listwise_mlp_3b_sbert.pt", ROOT / "Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt", True),
    ("artifacts/sbert_fusion_suite/sbert_fusion_suite_report.json", ROOT / "Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json", False),
]

HF_EXTRA_FILES = [
    ("models/04_bpr/bpr_clean_compat.pt", ROOT / "Kaggle/bpr/bpr_clean_compat.pt", False),
    ("models/04_bpr/bpr_clean_test_scores_fp16.npy", ROOT / "Kaggle/outputs/bpr_clean_test_scores_fp16.npy", False),
    ("models/07_hybrid_bpr/listwise_mlp_bpr_10ep_200kval.pt", ROOT / "Kaggle/outputs/listwise_mlp_bpr_10ep_200kval.pt", False),
]


def _exists_nonempty(dst: Path) -> bool:
    return dst.exists() and dst.stat().st_size > 0


def download_files(files: list[tuple[str, Path, bool]], force: bool = False) -> None:
    from huggingface_hub import hf_hub_download

    for src, dst, required in files:
        if not force and _exists_nonempty(dst):
            print(f"[skip] {dst.relative_to(ROOT)} ({dst.stat().st_size/1024/1024:.1f} MB)")
            continue
        print(f"[download] {src} -> {dst.relative_to(ROOT)}")
        try:
            cached = hf_hub_download(repo_id=HF_REPO, filename=src, repo_type="dataset")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, dst)
            print(f"[ok] {dst.relative_to(ROOT)} ({dst.stat().st_size/1024/1024:.1f} MB)")
        except Exception as e:
            if required:
                raise
            print(f"[optional-skip] {src}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download DATN demo artifacts from Hugging Face.")
    ap.add_argument("--force", action="store_true", help="Re-download files even if already present")
    ap.add_argument("--include-bpr", action="store_true", help="Also download optional BPR clean artifacts")
    args = ap.parse_args()

    files = list(HF_DEMO_FILES)
    if args.include_bpr:
        files.extend(HF_EXTRA_FILES)

    download_files(files, force=args.force)
    print("Done. Run the demo with:")
    print("  uv run uvicorn app.src.api.main:app --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
