# Model bundle (Books + Electronics)

## Chọn cho demo
- **Demo model (tốt nhất):** `listwise_mlp_10ep` (9 feature, listwise MLP).
- **2 baseline so sánh:** `ALS_implicit_cpu_aligned` và `SASRec_1head`.

| Model | Vai trò | HR@10 | NDCG@10 | MRR |
|---|---|---:|---:|---:|
| ALS_implicit_cpu_aligned | baseline 1 | 0.6887 | 0.5351 | 0.4971 |
| SASRec_1head | baseline 2 | 0.7070 | 0.4900 | 0.4342 |
| early_mlp_6feat_5ep | đối chứng | 0.7641 | 0.5794 | 0.5309 |
| **listwise_mlp_10ep** | **demo (tốt nhất)** | **0.7661** | **0.5830** | **0.5342** |

CI95 delta NDCG@10 (listwise - early_mlp): +0.00354 [+0.00345, +0.00363].

## Files trong git (nhỏ)
- `listwise_mlp_10ep.pt` — trọng số demo model.
- `early_mlp_state.pt`, `lgbm_reranker.txt` — đối chứng.
- `model_config.json` — kiến trúc/thông số/metric.
- `fusion_report.json`, `ci95_models.json` — evidence.

## Files lớn (không push git, cần có local/Kaggle)
- `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt` (SASRec checkpoint)
- `Kaggle/models/als_implicit_cpu/als_user_factors_aligned.npy`
- `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`
- `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`
- (để demo/rerun) `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy`, `Kaggle/outputs/als_clean_test_scores_fp16.npy`

## Demo offline (đã có score sẵn)
```bash
python scripts/demo_clean_rerank.py --n 10
```
Script in rank GT của từng mẫu cho 2 baseline + demo model.

## Demo API (local)
```bash
cd app && uvicorn src.api.main:app --reload --port 8000
# rồi mở:
# http://localhost:8000/demo/clean?n=10&offset=0
```
Endpoint trả JSON so sánh ALS vs SASRec vs `listwise_mlp_10ep` trên test sạch 1+100.

## Ghi chú
`app/` hiện dùng luồng serving cũ (ALS/BPR/SBERT/early_fusion_v3). `listwise_mlp_10ep` là reranker cho protocol 1+100. Demo online cần thêm SASRec inference + candidate flow.
