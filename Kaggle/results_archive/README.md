# Kết quả các thí nghiệm trước

Lưu nguyên file kết quả của các lần chạy trước, giữ đúng tên và thư mục con. Trọng số và ma trận điểm nặng của các lần chạy này nằm ở tag `truoc-khi-don`.

**Kết quả chính thức của báo cáo ở `Kaggle/outputs/`.** Số trong thư mục này chỉ để đối chiếu: nhiều lần chạy bị rò rỉ dữ liệu, thiếu lịch sử hoặc có điểm NaN.

File làm bằng chứng cho Bảng 5.5 (các lần chạy đã loại):

| File | Dòng trong Bảng 5.5 |
|---|---|
| `clean_eval_v1/clean_audit_results.json` | SASRec lộ đáp án (0.6499), MLP train trên test (0.8825), SBERT đời đầu (NDCG@10 0.0503) |
| `samplemodel/fusion_benchmark_no_sbert/final_test_comparison.md`, `.json` | Lịch sử thiếu tập train (SASRec 0.6068, LGBM 0.7687) |
| `models/eval_all_models_unified/all_15_artifacts_table_2gpu.md` | Điểm NaN bị xếp hạng 1 (HR@10 từ 0.97 đến 1.00) |

`docs_results/BAO_CAO_DATN_FINAL*.docx` là bản nháp cũ. Báo cáo chính thức: `submission/01_BaoCao/`.
