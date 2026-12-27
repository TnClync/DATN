# Kết quả đánh giá (Books + Electronics)

Kết quả/báo cáo sạch (cùng ma trận ứng viên 1+100, seed 2027, N=2.428.022; reranker fit trên val, chấm test 1 lần).

## Model được chọn
- `listwise_mlp_3b_sbert` (ALS + SASRec + SBERT, 14 đặc trưng, 1.025 tham số, fit 500k val users) — HR@10 **0.8009** / NDCG@10 **0.6122** (test).
- Demo chạy model chốt 3 nhánh. Bản 2 nhánh `listwise_mlp_10ep` (ALS + SASRec, 9 đặc trưng, 705 tham số, HR@10 0.7661 / NDCG@10 0.5830) giữ lại để so sánh.

## Báo cáo
- `BAO_CAO_DATN.md` — báo cáo chính.
- `BAO_CAO_DATN_CHI_TIET.md` — phụ lục + Q&A phản biện.
- `bao_cao_sbert.md` — chi tiết SBERT / fusion suite.
- `data_pipeline.md` — pipeline dữ liệu.

## Evidence (số gốc)
- `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json` — kết quả 3 nhánh +SBERT, paired delta, CI95.
- `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json` — coverage SBERT (930.488/930.677).
- `Kaggle/bpr/bpr_clean_local_test.json`, `Kaggle/bpr/bpr_clean_val_local.json` — BPR-MF sạch (best epoch 5).
- `Kaggle/outputs/hybrid_bpr_clean_200kval_report.json`, `Kaggle/outputs/early_mlp_bpr_clean_200kval_report.json` — hybrid +BPR 200k val.
- `Kaggle/outputs/ci95_clean_models.json` — CI95 bootstrap các model sạch.
- `Kaggle/outputs/fusion_clean_report.json` — kết quả clean 2 nhánh local.
- `Kaggle/outputs/kaggle_v5_clean_rerank_report.json` — xác nhận Kaggle v5.

## Ghi chú
- Không dùng số cũ có leak history/train-on-test làm kết luận.
- Kết quả các thí nghiệm trước: `Kaggle/results_archive/`. File lớn (`*.npy/*.npz/*.pt`) lưu bằng Git LFS.
