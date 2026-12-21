# Chương 4. Đánh giá kết quả (bản sửa số liệu sạch)

> Cập nhật: 21/12/2026. Số chính lấy từ run sạch `Kaggle/outputs/`. Số cũ bị loại có ghi lý do.

## 4.1. Dữ liệu và giao thức

- Dữ liệu: Amazon Reviews 2023, Books + Electronics (5-core).
- Giao thức: sampled 1+100 (1 positive + 100 negative, không nằm trong lịch sử user). Catalog âm gộp 2 domain.
- Test: 2.428.022 user. Val: 50.000 user (fit reranker).

**Quy tắc giao thức (bắt buộc):**
- Fit mô hình kết hợp trên val, chọn tham số trên val; chỉ chấm test (2.428.022 user) đúng 1 lần. (Run sạch đã báo cáo fit trên 50.000 user val subset; script hỗ trợ `USE_FULL_VAL=True` để fit full val.)
- SASRec dùng checkpoint 1-head (`num_heads=1`, `d_model=64`, `num_blocks=2`, `seq_len=50`). History test = `tr_flat + va_flat` (không chứa ground-truth test).
- ALS và SASRec chấm trên cùng candidate matrix 1+100 (cùng file ứng viên), cùng seed/logic với `Eval1Plus100Dataset`.
- Kiểm tra: NaN/Inf = 0; shape khớp (2.428.022,101) test, (50.000,101) val; `gt_in_history = 3.538/2.428.022 = 0,15%` (repeat purchase trong dữ liệu, không phải leak pipeline); SASRec chấm lại khớp `test_metrics` checkpoint.

## 4.2. Kết quả chính (sạch)

**Bảng 4.8 (sửa): Kết quả sampled 1+100 trên test sạch (2.428.022 user)**

| Mô hình | Số user test | HR@10 | NDCG@10 | MRR | Ghi chú |
|---|---:|---:|---:|---:|---|
| SBERT | 2.428.022 | 0.1076 | 0.0503 | 0.0484 | Gần random; không dùng |
| ALS | 2.428.022 | 0.6887 | 0.5351 | 0.4971 | Baseline CF |
| SASRec (1-head, tr+va) | 2.428.022 | 0.7070 | 0.4899 | 0.4220 | Khớp checkpoint (HR@10 0.70696, NDCG@10 0.48993) |
| Fusion tĩnh zscore (ALS+SASRec) | 2.428.022 | 0.7222 | 0.5522 | 0.5090 | Không train; α=0.25 |
| **early_mlp_clean (ALS+SASRec)** | **2.428.022** | **0.7641** | **0.5794** | **0.5309** | **Đề xuất; fit full val, test 1 lần** |
| listwise_mlp_10ep (9 feat, sạch) | 2.428.022 | 0.7649 | 0.5814 | 0.5332 | Tham chiếu; +0.0018 NDCG@10 |
| lgbm_reranker (9 feat, sạch) | 2.428.022 | 0.7652 | 0.5813 | 0.5331 | Tham chiếu; +0.0017 NDCG@10 |

Nhận xét:
- `early_mlp_clean` đạt HR@10 0.7641, NDCG@10 0.5794: cao hơn ALS +0.0754 HR@10 (+10,9%) và +0.0443 NDCG@10 (+8,3%); cao hơn fusion tĩnh +0.0419 HR@10 và +0.0272 NDCG@10.
- LGBM/listwise chỉ nhỉnh +0,0017 NDCG@10 (chưa CI95), nên giữ `early_mlp_clean` làm model chốt.

**Bảng 4.9 (sửa): Ảnh hưởng SBERT**

| Cấu hình | HR@10 | NDCG@10 | Kết luận |
|---|---:|---:|---|
| ALS + SASRec (fusion sạch) | 0.7222–0.7640 | 0.5522–0.5796 | Có lợi |
| SBERT đơn lẻ | 0.1076 | 0.0503 | Gần random (HR@10 random ~0.099) |
| ALS + SASRec + SBERT | Không dùng | Không dùng | SBERT val lệch shape; thêm vào static làm giảm điểm |

## 4.3. Vì sao số cũ cao hơn (lỗi, không phải model mạnh)

Các số cũ (SASRec 0.6499/0.4291; fusion tĩnh 0.7495/0.6253; Fusion MLP 0.7997/0.6776; GBDT 0.8046/0.6776) **không dùng làm kết luận**.

1. **Leak target vào history test của SASRec:** pipeline eval cũ (`sasrec_worker_subproc.py` + cell 15 `als-sasrec(4).ipynb`) truyền `te_flat` làm history test. Phần tử cuối của `te_flat` chính là ground-truth item. Do đó 100% user có đáp án nằm trong input (93,9% user có history chỉ đúng 1 item = đáp án).
2. **Sai cấu hình head:** worker eval dùng `N_HEADS=2` trong khi checkpoint train `num_heads=1`.
3. **Hậu quả:** SASRec score bị sai; mọi fusion ăn theo SASRec score đó cũng sai. Kiểm tra "NaN=0 / không lệch dòng / shuffle không đổi" không bắt được lỗi này.
4. **Cách sửa:** chấm lại SASRec bằng checkpoint 1-head, history = `tr_flat + va_flat`, seed 2027, cùng logic `Eval1Plus100Dataset`. Kết quả khớp checkpoint: HR@10 0.706960, NDCG@10 0.489926.
5. **Lưu ý:** điểm SASRec sạch (0.4899 NDCG@10) cao hơn điểm SASRec leak cũ (0.4291) — leak làm hỏng đánh giá/so sánh, không phải làm đẹp số SASRec; nhưng toàn bộ bảng fusion cũ vẫn vô hiệu vì dựa trên input sai.

## 4.4. Ablation/đối chứng thêm

| Biến thể (cùng input sạch) | Hit@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| ALS only | 0.6887 | 0.5351 | 0.4971 |
| SASRec only | 0.7070 | 0.4899 | 0.4220 |
| rank_als_sas α=0.25 | 0.7180 | 0.5516 | 0.5086 |
| zscore_als_sas α=0.25 | 0.7222 | 0.5522 | 0.5090 |
| rrf60_equal | 0.7243 | 0.5476 | 0.5033 |
| **early_mlp_clean (chốt, full val)** | **0.7641** | **0.5794** | **0.5309** |
| listwise_mlp_10ep | 0.7649 | 0.5814 | 0.5332 |
| lgbm_reranker | 0.7652 | 0.5813 | 0.5331 |

## 4.5. Hạn chế

- 0,15% user có repeat-purchase (item đích từng có trong tr+va); giữ nguyên theo định nghĩa checkpoint, ảnh hưởng ~1e-5.
- Val dễ hơn test (ALS val HR@10 0.7442 / NDCG@10 0.5953 vs test 0.6887 / 0.5351); test chỉ chấm 1 lần.
- SBERT chỉ có cho Books và lệch shape val; cần chấm lại SBERT trên cùng candidate matrix val/test trước khi kết luận lại.
- LGBM/listwise chưa bootstrap CI (đã có CI95 cho ALS/SASRec/static/early_mlp_clean).

## 4.6. Lý do chọn 5 epoch cho `early_mlp_clean`

Probe trên val (không dùng test), cùng họ reranker:

| Epoch | Val NDCG@10 |
|---:|---:|
| 1 | 0,6263 |
| 5 | 0,6327 |
| 10 | 0,6329 |
| 20 | 0,6335 |

Epoch 5→20 chỉ tăng +0,0008 (gần bão hòa); epoch 1→5 cho +0,0064. Model nhỏ (6→32→1) nên 5 epoch đủ, tránh train thừa. Run fit-full-val cuối chưa log curve/early-stopping chính thức (hạn chế), nhưng test chấm 1 lần và CI95 xác nhận gain (+0,02718 NDCG@10 vs zscore, CI95 [+0,02699, +0,02738]; +0,04433 vs ALS, CI95 [+0,04410, +0,04455]).

## 4.7. Nguồn số liệu

- `Kaggle/outputs/fusion_clean_report.json`
- `Kaggle/outputs/sasrec_clean_check.json`
- `Kaggle/outputs/extra_rerankers_clean.json`
- `Kaggle/outputs/clean_model_verification.json`
- `Kaggle/outputs/ci95_clean_models.json`
- Script: `Kaggle/outputs/score_sasrec_clean.py`, `Kaggle/outputs/fusion_clean.py`
- Train SASRec: `/home/clyde/Downloads/sasrec-paper(3).ipynb`

## 4.8. Code và kết quả chạy cũ

**Code dùng cho kết quả sạch**
- `/home/clyde/Downloads/sasrec-paper(3).ipynb` — train SASRec (1-head, `tr+va`).
- `Kaggle/outputs/score_sasrec_clean.py` — chấm lại SASRec sạch.
- `Kaggle/outputs/fusion_clean.py` — chấm ALS cùng matrix + fit reranker (full val).

**Code cũ đã vá / chỉ tham chiếu**
- `Kaggle/models/sasrec_worker_subproc.py` — worker cũ (đã vá default 1-head + mask gt-in-seq).
- `Kaggle/als-sasrec(4).ipynb` — eval/fusion cũ (đã vá cell 15, không dùng `te_flat`).
- `/home/clyde/Downloads/notebookd8843132fb.ipynb`, `Kaggle/samplemodel/*` — run thử, có lỗi history/head.

**Kết quả cũ (không dùng)**
- SASRec 0,6499/0,4291 (`clean_audit_results.json`) — leak `te_flat`.
- Fusion 0,6364/0,6406/0,6507/0,7414 (`remaining_models_audit.json`, rerank_mlp_clean_split) — leak hoặc train-on-test.
- Samplemodel 0,7299/0,5651/0,7687/0,5980 (`samplemodel/fusion_benchmark_no_sbert/benchmark_no_sbert.json`) — input SASRec sai history.
- 0,97–1,0 (`final_verification_check.json`) — NaN evaluator.
