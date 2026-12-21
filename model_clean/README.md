# Clean model bundle (Books + Electronics)

## Chọn cho demo
- **Demo model:** `early_mlp_clean` (ALS+SASRec, MLP 6→32→1).
- **2 baseline so sánh:** `ALS_implicit_cpu_aligned` và `SASRec_1head_clean`.

| Model | Vai trò | HR@10 | NDCG@10 | MRR |
|---|---|---:|---:|---:|
| ALS_implicit_cpu_aligned | baseline 1 | 0.6887 | 0.5351 | 0.4971 |
| SASRec_1head_clean | baseline 2 | 0.7070 | 0.4900 | 0.4342 |
| **early_mlp_clean** | **demo** | **0.7641** | **0.5794** | **0.5309** |

## Files trong git (nhỏ)
- `early_mlp_clean_state.pt` — trọng số demo model.
- `model_config.json` — kiến trúc/thông số/metric.
- `fusion_clean_report.json`, `ci95_clean_models.json` — evidence.
- `listwise_mlp_10ep_clean.pt`, `lgbm_reranker_clean.txt` — đối chứng thêm (không dùng demo).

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

## Ghi chú
`app/` hiện dùng luồng serving cũ (ALS/BPR/SBERT/early_fusion_v3). `early_mlp_clean` là reranker sạch cho protocol 1+100. Demo online cần thêm SASRec inference + candidate flow.
