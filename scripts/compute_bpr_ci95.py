"""Compute 2,000-resample user-level bootstrap 95% CI for standalone BPR-MF on the clean 1+100 test set.

Reads Kaggle/outputs/bpr_clean_test_scores_fp16.npy (N = 2,428,022 users x 101 candidates)
and writes Kaggle/outputs/bpr_clean_ci95.json for Table 5.2 reproducibility.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORES_PATH = ROOT / "Kaggle/outputs/bpr_clean_test_scores_fp16.npy"
OUT_PATH = ROOT / "Kaggle/outputs/bpr_clean_ci95.json"
B_RESAMPLES = 2000
SEED = 2026


def main() -> None:
    scores = np.load(SCORES_PATH, mmap_mode="r")
    n = len(scores)

    nd10_avg = np.empty(n, dtype=np.float32)
    hr10_avg = np.empty(n, dtype=np.float32)
    nd10_strict = np.empty(n, dtype=np.float32)

    chunk = 400_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sc = np.asarray(scores[s:e], dtype=np.float32)
        r_gt = (sc[:, 1:] > sc[:, :1]).sum(axis=1).astype(np.float32)
        r_ge = (sc[:, 1:] >= sc[:, :1]).sum(axis=1).astype(np.float32)

        nd_gt = np.where(r_gt < 10, 1.0 / np.log2(r_gt + 2.0), 0.0)
        nd_ge = np.where(r_ge < 10, 1.0 / np.log2(r_ge + 2.0), 0.0)
        nd10_avg[s:e] = 0.5 * (nd_gt + nd_ge)
        hr10_avg[s:e] = 0.5 * ((r_gt < 10).astype(np.float32) + (r_ge < 10).astype(np.float32))
        nd10_strict[s:e] = nd_gt

    rng = np.random.default_rng(SEED)
    bn_avg = np.empty(B_RESAMPLES, dtype=np.float64)
    bh_avg = np.empty(B_RESAMPLES, dtype=np.float64)
    bn_strict = np.empty(B_RESAMPLES, dtype=np.float64)

    for i in range(B_RESAMPLES):
        bi = rng.integers(0, n, size=n, dtype=np.int32)
        bn_avg[i] = nd10_avg[bi].mean()
        bh_avg[i] = hr10_avg[bi].mean()
        bn_strict[i] = nd10_strict[bi].mean()

    result = {
        "model": "BPR-MF",
        "source_scores": "Kaggle/outputs/bpr_clean_test_scores_fp16.npy",
        "n": int(n),
        "bootstrap_resamples": B_RESAMPLES,
        "seed": SEED,
        "tie_handling": "midpoint_fp16_matching_fp32_report",
        "hit@10": float(hr10_avg.mean()),
        "hit@10_ci95": [float(x) for x in np.quantile(bh_avg, [0.025, 0.975])],
        "ndcg@10": float(nd10_avg.mean()),
        "ndcg@10_ci95": [float(x) for x in np.quantile(bn_avg, [0.025, 0.975])],
        "strict_gt_tie_rule": {
            "ndcg@10": float(nd10_strict.mean()),
            "ndcg@10_ci95": [float(x) for x in np.quantile(bn_strict, [0.025, 0.975])],
        },
    }
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
