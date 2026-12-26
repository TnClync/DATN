# Model demo bundle (Books + Electronics)

Nguồn sự thật cho cấu hình: `model_demo/model_config.json`.

## Mô hình

| Model | Vai trò | Features | HR@10 | NDCG@10 | MRR |
|---|---|---:|---:|---:|---:|
| ALS_implicit_cpu_aligned | baseline | - | 0.6887 | 0.5351 | 0.4971 |
| SASRec_1head | baseline | - | 0.7070 | 0.4900 | 0.4342 |
| listwise_mlp_10ep | realtime/2-branch (ALS+SASRec) | 9 | 0.7661 | 0.5830 | 0.5342 |
| **listwise_mlp_3b_sbert** | **offline model chốt (ALS+SASRec+SBERT)** | **14** | **0.8009** | **0.6122** | **0.5618** |

- Protocol: 1 positive + 100 negatives (seed 2027), leave-last-one-out, **2,428,022** users, chấm test 1 lần (không train-on-test).
- CI95 NDCG@10 (model chốt): [0.61166, 0.61268].

## Files trong repo

- `listwise_mlp_10ep.pt` — trọng số 2-branch realtime/ablation.
- `early_mlp_state.pt`, `lgbm_reranker.txt` — đối chứng.
- `model_config.json` — cấu hình + metric + data sources.
- `fusion_report.json`, `ci95_models.json` — evidence.
- `demo_products.json` — metadata sản phẩm cho UI demo.

## Nguồn dữ liệu / artifacts cần có local (không commit)

**Offline demo (/demo/clean, mặc định 3 nhánh):**
- `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy`
- `Kaggle/outputs/als_clean_test_scores_fp16.npy`
- `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy`
- `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`
- `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`

**Realtime recommend (/recommend, 2 nhánh):**
- `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`
- `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt`
- `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`
- `model_demo/listwise_mlp_10ep.pt`

## Chạy demo

```bash
# Offline so sánh ALS / SASRec / model chốt (3 nhánh)
python scripts/demo_clean_rerank.py --n 10

# API + UI
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# http://localhost:8000/demo/clean?n=10&offset=0&model=3b
```

Ghi chú: `/demo/clean` mặc định dùng `listwise_mlp_3b_sbert` (offline). `/recommend` dùng `listwise_mlp_10ep` (realtime, 2 nhánh) vì không có SBERT runtime cho user mới.
