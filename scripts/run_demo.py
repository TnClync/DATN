#!/usr/bin/env python
"""Chạy demo inference với artifact tải từ Hugging Face.

Usage:
    # 1. Tải artifact (chỉ cần 1 lần)
    python scripts/download_demo_artifacts.py

    # 2. Chạy demo
    python scripts/run_demo.py --customer-id 12345 --top-k 10
    python scripts/run_demo.py --customer-id 12345 --model early_fusion_v3 --top-k 10
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR
from src.serving.pipeline import RecommenderPipeline


def main():
    ap = argparse.ArgumentParser(description="Demo inference recommender")
    ap.add_argument("--customer-id", type=int, default=12345, help="User index (phải có trong user_ids)")
    ap.add_argument("--top-k", type=int, default=10, help="Số gợi ý")
    ap.add_argument("--model", type=str, default="als",
                    help="Model: als, bpr, late_fusion, sbert, early_fusion_v3, deep_early, ...")
    ap.add_argument("--min-interactions", type=int, default=5,
                    help="Số tương tác tối thiểu trước khi gợi ý cá nhân hóa")
    args = ap.parse_args()

    if not ARTIFACTS_DIR.exists():
        print("ERROR: Không tìm thấy thư mục artifacts/.")
        print("Chạy trước: python scripts/download_demo_artifacts.py")
        sys.exit(1)

    model = "early_fusion_v3" if args.model == "early_fusion" else args.model
    cf_name = "bpr" if model == "bpr" else "als"
    print(f"Đang tải pipeline (model={model})...")
    pipe = RecommenderPipeline(cf_model_name=cf_name, use_reranker=False)
    pipe.load()

    if not pipe._available:
        print("ERROR: Pipeline không khả dụng. Kiểm tra artifacts.")
        sys.exit(1)

    history: list[int] = []
    hdb = ARTIFACTS_DIR / "user_history.db"
    if hdb.exists():
        try:
            conn = sqlite3.connect(str(hdb))
            row = conn.execute("SELECT items FROM history WHERE user_idx = ?",
                               (args.customer_id,)).fetchone()
            conn.close()
            if row and row[0] is not None:
                import numpy as np
                history = [int(x) for x in np.frombuffer(row[0], dtype=np.int32)]
        except Exception:
            history = []

    n_hist = len(history)
    print(f"\nUser_idx={args.customer_id} | history={n_hist} tương tác | ngưỡng={args.min_interactions}")
    if n_hist < args.min_interactions:
        print(f"Chưa đủ {args.min_interactions} tương tác (hiện có {n_hist}) -> chưa gợi ý cá nhân hóa.")
        print("Hãy thêm tương tác cho user này, hoặc giảm --min-interactions để demo.")
        print("-" * 60)
        print(f"History: {n_hist} items | Head status: {pipe.head_status}")
        return

    print(f"Gợi ý top-{args.top_k} sản phẩm user có thể quan tâm (model={model}):")
    print("-" * 60)
    items = pipe.recommend(args.customer_id, user_history=history, k=args.top_k, model=model)
    if not items:
        print("  Không có gợi ý.")
    for rank, item in enumerate(items, 1):
        print(f"  {rank:2d}. item_id={item}")
    print("-" * 60)
    print(f"History: {n_hist} items | Head status: {pipe.head_status}")


if __name__ == "__main__":
    main()
