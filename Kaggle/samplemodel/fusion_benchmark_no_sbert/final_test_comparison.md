# Final Test Comparison (Books+Electronics, 1+100)

| Role / Model | Type | Hit@10 | NDCG@10 | MRR | Status |
|---|---|---:|---:|---:|---|
| Best Overall: `lgbm_reranker` | Val-fitted (GBDT) | 0.7687 | 0.5980 | 0.5534 | Saved (`lgbm_reranker_booster.txt`) |
| Neural Baseline: `listwise_mlp_10ep` | Val-fitted (CE 101) | 0.7450 | 0.5801 | 0.5376 | Saved (`listwise_mlp_10ep.pt`) |
| Zero-shot Fallback: `rrf60_equal` | Static late fusion | 0.7042 | 0.5422 | 0.5022 | Legacy table ref (GPU re-check: 0.5502) |
| Ablation (Negative): `inblock_sasrec_ep20` | In-block | 0.5441 | 0.3490 | 0.3055 | Saved (`inblock_sasrec_best.pt`) |

## Reconciliation Notes
- Legacy `rrf60_equal` NDCG@10: `0.5422` vs GPU re-check: `0.5502` (diff `+0.0080`).
- Audit counts: `n=2428022`, `nan_sas=0`, `nan_als=0`, `idx_present=True`.
- Saturation check: RRF60 `val` peak at `alpha=0.4` (`0.5537`), `spread(0.4..0.6)=0.014`; MLP-GPU probe plateaus at epoch 2-3 (`0.5244 -> 0.5227`).
