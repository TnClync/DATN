# Model demo bundle (Books + Electronics)

Nguồn sự thật: `model_config.json`. Hướng dẫn cài đặt/chạy: xem `README.md` ở gốc repo.

| Model | Vai trò | Features | HR@10 | NDCG@10 | MRR |
|---|---|---:|---:|---:|---:|
| ALS_implicit_cpu_aligned | baseline | - | 0.6887 | 0.5351 | 0.4971 |
| SASRec_1head | baseline | - | 0.7070 | 0.4900 | 0.4342 |
| `listwise_mlp_10ep` | realtime `/recommend` (ALS+SASRec) | 9 | 0.7661 | 0.5830 | 0.5342 |
| **`listwise_mlp_3b_sbert`** | **offline `/demo/clean` (chốt, +SBERT)** | **14** | **0.8009** | **0.6122** | **0.5618** |

Protocol: 1 positive + 100 negatives (seed 2027), leave-last-one-out, 2.428.022 users, chấm test 1 lần. CI95 NDCG@10 (3b): [0.61166, 0.61268].

Files trong bundle: `listwise_mlp_10ep.pt` (realtime), `early_mlp_state.pt` + `lgbm_reranker.txt` (đối chứng), `model_config.json`, `fusion_report.json`, `ci95_models.json`, `demo_products.json`. Trọng số 3b nằm ở `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`.
