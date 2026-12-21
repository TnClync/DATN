# Clean model bundle (Books + Electronics)

Model chốt cho báo cáo: **`early_mlp_clean`** (rerank ALS+SASRec).

## Files trong git (nhỏ)
- `early_mlp_clean_state.pt` — trọng số model chốt.
- `listwise_mlp_10ep_clean.pt`, `lgbm_reranker_clean.txt` — reranker đối chứng.
- `model_config.json` — kiến trúc/thông số/metric.
- `fusion_clean_report.json`, `ci95_clean_models.json` — evidence.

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

## Ghi chú app
`app/` hiện dùng luồng serving cũ (ALS/BPR/SBERT/early_fusion_v3). `early_mlp_clean` là reranker sạch cho protocol 1+100 (ALS+SASRec). Muốn demo online cùng luồng app cần thêm SASRec inference + candidate flow; hiện chưa nối để tránh dùng nhầm artifact.
