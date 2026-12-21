# Kết quả đánh giá (Books + Electronics)

## Báo cáo chính
- `bao_cao_tong_hop_danh_gia.md` — báo cáo tổng hợp (model chốt, số liệu sạch, CI95, thông số, kiểm tra leak).
- `Chuong4_danh_gia_sua.md` — Chương 4 dạng luận văn.
- `HoThiLinh_Chuong4_sua_clean.docx` — bản Word.

## Model chốt
- `early_mlp_clean` (ALS + SASRec, MLP 6→32→1, fit full val, test 1 lần).
- Số test sạch: HR@10 0.7641 / NDCG@10 0.5794 / MRR 0.5309.

## Evidence (trong repo)
- `Kaggle/outputs/fusion_clean_report.json` — kết quả clean local.
- `Kaggle/outputs/ci95_clean_models.json` — bootstrap CI95.
- `Kaggle/outputs/kaggle_v5_clean_rerank_report.json` — xác nhận Kaggle v5.
- `Kaggle/outputs/sasrec_clean_check.json` — SASRec khớp checkpoint.
- `Kaggle/outputs/clean_model_verification.json` — kiểm tra shape/NaN/leak.
- `Kaggle/outputs/early_mlp_clean_state.pt` — trọng số model chốt.
- `Kaggle/outputs/score_sasrec_clean.py`, `Kaggle/outputs/fusion_clean.py` — script đánh giá sạch.

## Ghi chú
- Không dùng số cũ có leak history/train-on-test làm kết luận.
- File lớn (`*.npy/*.npz`, model dirs) và `task.txt` (token) không push.
