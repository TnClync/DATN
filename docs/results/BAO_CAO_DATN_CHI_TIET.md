# Phụ lục và ghi chú chi tiết — Báo cáo DATN

Tài liệu này chứa phần phụ lục và Q&A phản biện tách ra từ `BAO_CAO_DATN.md` để báo cáo chính gọn hơn. Các số liệu giữ nguyên như bản chính.

---

### 4.5.5 Tổng hợp lập luận phương pháp & giải đáp câu hỏi phản biện

| Câu hỏi thường gặp khi bảo vệ | Lập luận & bằng chứng trả lời |
|---|---|
| *Tại sao chọn kiến trúc hai giai đoạn (base model → MLP reranker) thay vì train một mạng end-to-end?* | (1) Dễ kiểm toán và khoanh vùng lỗi — nhờ tách riêng nên nhóm phát hiện được lỗi lịch sử SASRec và NaN; (2) tầng kết hợp cực nhẹ (705–897 tham số), học vài phút trên CPU; (3) dễ thay/thêm nhánh mới (như vừa thêm BPR-MF) mà không phải huấn luyện lại ALS hay SASRec. |
| *Tại sao chọn `Listwise MLP` thay vì `Early MLP` hay `LGBMRanker`?* | So với `Early MLP` (BCE pointwise), `Listwise CE` tối ưu trực tiếp việc đẩy 1 đáp án lên trên 100 mẫu âm của cùng user nên thắng nhất quán ở cả 2 nhánh (`+0,00354` NDCG@10) và 3 nhánh (`+0,0025` NDCG@10, CI95 không chồng lấp). So với `LGBMRanker`, ở bản 2 nhánh hai mô hình hòa nhau về độ chính xác nhưng MLP chỉ 705 tham số, không phụ thuộc runtime LightGBM và dễ nhúng vào dịch vụ FastAPI. |
| *Tại sao chỉ train 10 epoch cho reranker?* | Probe bão hòa trên val (mục 4.4.3) cho thấy `early_mlp` `5 → 20` epoch chỉ tăng `+0,0008` và `listwise_mlp` `5 → 10` epoch chỉ tăng `+0,0003` NDCG@10 (HR@10 đứng yên từ epoch 7 → 10). Phần lớn cải thiện diễn ra ở epoch 1–3; muốn tăng tiếp phải thêm tín hiệu mới chứ không phải tăng epoch. |
| *Tại sao kết quả cuối (0,7661 / 0,7829) thấp hơn bản đầu (0,8825)?* | Bản `0,8825` bị lỗi `train-on-test` (học trên 80% tập test), còn các bản `0,97–1,0` bị lỗi NaN xếp hạng 1. Sau khi sửa sạch (`col0 == te[-1] = 1,000000`, `neg == gt = 0`, test chấm 1 lần), con số thấp hơn nhưng trung thực và tái lập được. |
| *Tại sao `val NDCG@10 (~0,63)` cao hơn `test (~0,58)`?* | Không phải do reranker overfit (chỉ 705–897 tham số), mà do lệch phân phối thời gian giữa val và test: ngay cả ALS (không học từ val hay test) cũng có val `0,5917` so với test `0,5351`. |
| *Tại sao chọn `listwise_mlp_3b_sbert` làm mô hình chốt thay vì `inblock_gated` hay thêm `BPR-MF`?* | `listwise_mlp_3b_sbert` đạt cùng `NDCG@10 = 0,6122` và `MRR = 0,5618` với `inblock_gated` (CI95 trùng nhau) nhưng chỉ có 1.025 tham số nên gọn, dễ retrain và phục vụ hơn. So với thêm `BPR-MF` (`0,5987`), thêm `SBERT` vừa cao hơn **`+0,0135` NDCG@10**, vừa giải quyết được **item cold-start** (encode sản phẩm mới trong vài ms) và không tốn thêm bảng embedding CF tĩnh khổng lồ. |
| *Tại sao SBERT trước kia gần ngẫu nhiên (`0,0503`) mà nay lại tăng vọt lên `0,8011 / 0,6122`?* | Phiên bản cũ (`nguynteo/meybert`) bị lỗi ánh xạ và chỉ có Books nên cosine bị lệch item. Khi dựng lại đúng `item_idx` (`1..930.677`) cho cả Books (`99,99%`) và Electronics (`99,94%`) từ `nguynteo/mateea`, SBERT đơn lẻ tăng lên `0,4987 / 0,3022` và kéo cả 4 kiểu fusion tăng mạnh (`+0,0296` NDCG@10 với CI95 tách rời hoàn toàn). |


---

# PHỤ LỤC

## Phụ lục A. Cấu hình model chốt

Nguồn `model_demo/model_config.json`:

```json
{
  "demo_model": "listwise_mlp_10ep",
  "baselines": ["ALS_implicit_cpu_aligned", "SASRec_1head"],
  "features_9": ["sas_z", "als_z", "sas_rank", "als_rank", "sas_rrf60", "als_rrf60", "rank_gap", "rank_product", "log1p(hist_len)"],
  "arch": "Linear(9,64)->GELU->Dropout(0.1)->Linear(64,1)",
  "loss": "CrossEntropy (listwise, target=0)",
  "optimizer": "AdamW lr=1e-3 weight_decay=1e-4",
  "epochs": 10, "batch_size": 512, "seed": 42,
  "fit_on": "full val (2,428,022 users)",
  "scored_on": "full test (2,428,022 users) once",
  "HR@10": 0.766136, "NDCG@10": 0.582954
}
```

## Phụ lục B. Artifact và nguồn số liệu sạch

| File | Vai trò |
|---|---|
| `Kaggle/outputs/fusion_clean_report.json` | Điểm test sạch ALS/SASRec/Early MLP |
| `Kaggle/outputs/ci95_clean_models.json` | CI95 bootstrap 2.000 lần |
| `Kaggle/outputs/kaggle_v5_clean_rerank_report.json` | Xác nhận chạy lại Kaggle T4×2 |
| `Kaggle/bpr/bpr_clean_local_test.json` | Kết quả đầy đủ BPR-MF sạch val/test |
| `Kaggle/outputs/early_mlp_bpr_clean_200kval_report.json` | Kết quả Early MLP 3 nhánh (ALS+SASRec+BPR, 200k val) + CI95 |
| `Kaggle/outputs/early_mlp_bpr_5ep_200kval.pt` | Checkpoint Early MLP 3 nhánh (10 feat, 385 tham số) |
| `Kaggle/outputs/hybrid_bpr_clean_200kval_report.json` | Kết quả Listwise MLP 3 nhánh (ALS+SASRec+BPR, 200k val) + CI95 |
| `Kaggle/outputs/listwise_mlp_bpr_10ep_200kval.pt` | Checkpoint Listwise MLP 3 nhánh (12 feat, 897 tham số) |
| `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json` | Coverage SBERT sạch (`930.488 / 930.677`, `99,98%`) |
| `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json` | Báo cáo 4 kiểu fusion SBERT (`Late`, `Early`, `Listwise`, `In-Block Gated`) + paired CI95 |
| `Kaggle/outputs/sbert_fusion_suite/*.pt` | Checkpoints 2b và 3b `+SBERT` từ Kaggle |
| `docs/results/bao_cao_sbert.md` | Báo cáo chi tiết thực nghiệm nhánh SBERT (trước/sau khi sửa ánh xạ) |
| `model_demo/model_config.json`, `model_demo/listwise_mlp_10ep.pt` | Model chốt và cấu hình |
| `New Data/5core_prepped/5core_prepped/split_metadata.json` | Số liệu split theo domain |
| `docs/results/data_pipeline.md`, `docs/assets/data_pipeline.png` | Sơ đồ/schema xử lý dữ liệu |
| `DEMO_REQUIREMENTS.md` | Hướng dẫn tải artifact và chạy demo |

Artifact lớn nằm ngoài git: `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt`, `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`. Các file `.pt/.npy/.npz` đi qua Git LFS (`.gitattributes`); giữ working tree sạch, không stage các bản `.pt` bị LFS thay đổi ngoài ý muốn.

## Phụ lục C. Khắc phục sự cố demo hay gặp

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| `/recommend` và `/users/sample` trả 500 | File `app/artifacts_combined/customer_mapping.db` tồn tại nhưng 0 byte (tạo nhầm bởi `sqlite3.connect`) → query bảng `users` lỗi | Xóa file 0 byte đó; API tự fallback |
| `FileNotFoundError: Kaggle/...` | Chưa kéo Git LFS | `git lfs pull` |
| Ảnh/tên sản phẩm trống | Thiếu `item_metadata.db` | Tải từ HF theo `DEMO_REQUIREMENTS.md` |
| Port 8000 bận | Process uvicorn khác | `ps -ef | grep uvicorn`, đổi `--port 8001` |
| Kết quả tab Gợi ý không đổi khi nhập history | history < 5 item → fallback most-popular (thiết kế) | Nhập ≥ 5 item ID |

## Phụ lục D. Danh mục bảng chính

| Bảng | Nội dung |
|---|---|
| Bảng 3.1 | Siêu tham số các thành phần |
| Bảng 3.2 | Chín đặc trưng listwise |
| Bảng 4.1 | Số liệu split theo domain |
| Bảng 4.2 | Kết quả chính trên test sạch |
| Bảng 4.3 | CI95 NDCG@10 và delta |
| Bảng 4.4 | So sánh theo nhiều khía cạnh |
