# Báo cáo thực nghiệm nhánh SBERT (Content-Based) và Fusion Suite

> **Cập nhật 22/12/2026:** Sau khi sửa đúng ánh xạ `item_idx` (`1..930.677`) cho cả **Books** và **Electronics** (coverage **99,98%**), nhánh SBERT đã được chạy lại sạch trên Kaggle và thử nghiệm trên **4 kiểu fusion** (`Late tĩnh`, `Early BCE MLP`, `Listwise Rerank MLP`, `In-Block Gated Residual`) với kiểm định **paired bootstrap CI95 (2.000 lần)** trên **full test 2.428.022 user**.
>
> **Nguồn dẫn chứng:**
> - Kernel encode & eval độc lập: `minhteonguyn/sbert-clean-930k-eval` (`scriptVersionId=386379434`)
> - Kernel fusion suite: `minhteonguyn/sbert-fusion-suite-clean`
> - Coverage: `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json`
> - Báo cáo & CI95 đầy đủ: `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`
> - Checkpoints: `Kaggle/outputs/sbert_fusion_suite/{early_mlp_2b,early_mlp_3b_sbert,listwise_mlp_2b,listwise_mlp_3b_sbert,inblock_gated_3b_sbert}.pt`

---

## 1. Mục tiêu

Trả lời dứt điểm câu hỏi nghiên cứu **RQ2**: *khi embedding nội dung SBERT được ánh xạ đúng cho toàn bộ danh mục gộp 930.677 sản phẩm (Books + Electronics), nhánh nội dung có đóng góp thực sự vào mô hình kết hợp với ALS và SASRec hay không, và kiểu fusion nào khai thác tốt nhất tín hiệu này?*

---

## 2. Thiết kế thực nghiệm & kiểm soát rò rỉ

| Mục | Thiết lập |
|---|---|
| Mô hình mã hóa | `sentence-transformers/all-MiniLM-L6-v2` (384 chiều, L2-normalized, `fp16`) |
| Nguồn văn bản | `nguynteo/mateea` (`combined_cb_prep/meta_text.parquet`) |
| Ánh xạ sản phẩm | Dựng lại `item_idx` 1-based (`1..930.677`) từ `minhteonguyn/data-prep` bằng `pd.factorize(sort=False)` khớp `prepped_Books_Electronics_m0.npz` (`Books: 1..743.625`, `Electronics: 743.626..930.677`) |
| Biểu diễn người dùng | Trung bình L2-norm vector SBERT của các sản phẩm trong lịch sử (`val`: `tr`; `test`: `tr + va`, không chứa đáp án) |
| Hàm điểm | Cosine similarity (tích vô hướng giữa 2 vector L2-norm) |
| Giao thức đánh giá | `1+100` sạch, seed `2027`, cùng ma trận ứng viên với ALS & SASRec (`assert shape == (2.428.022, 101)` và `col0 == test_gts`) |
| Dữ liệu học tầng fusion | `500.000` user tập `val` (chỉ để fit); chấm trên **full `test` 2.428.022 user đúng 1 lần** |
| Kiểm định thống kê | Bootstrap 2.000 lần (độc lập và bắt cặp `paired Δ`) trên cùng 2.428.022 user test |

---

## 3. Coverage dữ liệu (so sánh trước và sau khi sửa)

| Phiên bản | Books | Electronics | Tổng catalog (`930.677`) | Tình trạng |
|---|---:|---:|---:|---|
| **Bản cũ** (`nguynteo/meybert`) | Chỉ có Books | **Thiếu** | Lệch shape/ánh xạ | Hỏng tín hiệu (`NDCG@10 ≈ 0,0503`) |
| **Bản mới sạch** (`nguynteo/mateea`) | **`743.554 / 743.625` (99,99%)** | **`186.934 / 187.052` (99,94%)** | **`930.488 / 930.677` (99,98%)** | Sạch, khớp hoàn toàn `item_idx` |

---

## 4. Kết quả SBERT đơn lẻ (`1+100`, `N = 2.428.022`)

| Mô hình | HR@5 | NDCG@5 | HR@10 (CI95) | NDCG@10 (CI95) | HR@20 | NDCG@20 | MRR |
|---|---:|---:|---|---|---:|---:|---:|
| Ngẫu nhiên (tham chiếu) | `0,0495` | `0,0292` | `0,0990` | `0,0450` | `0,1980` | `0,0697` | `0,0515` |
| SBERT bản cũ (lỗi ánh xạ) | — | — | `~0,09` | `~0,0503` | — | — | — |
| **SBERT bản mới sạch** | **`0,3488`** | **`0,2541`** | **`0,4987`** `[0,49812; 0,49934]` | **`0,3022`** `[0,30177; 0,30269]` | **`0,7061`** | **`0,3545`** | **`0,2649`** |

**Nhận xét:** Sau khi sửa đúng ánh xạ, SBERT đơn lẻ tăng từ mức ngẫu nhiên (`0,0503`) lên **`NDCG@10 = 0,3022`** (gấp **~6,7×** mức ngẫu nhiên) và **`HR@20 = 0,7061`**.

---

## 5. Kết quả thử nghiệm 4 kiểu Fusion (`ALS + SASRec` vs `+ SBERT`)

Tất cả được huấn luyện trên cùng `500.000` user `val` (trừ bản tĩnh) và chấm trên cùng **full test `2.428.022` user** (`Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`):

| Kiểu fusion | Không SBERT (HR@10 / NDCG@10 / MRR) | **+ SBERT (HR@10 / NDCG@10 / MRR)** | HR@20 / NDCG@20 (+SBERT) | CI95 NDCG@10 (+SBERT) |
|---|---:|---:|---:|---|
| **Late Fusion — RRF60** (tĩnh) | `0,7243 / 0,5476 / 0,5033` | **`0,7363 / 0,5548 / 0,5087`** | `0,8396 / 0,5807` | `[0,55431; 0,55534]` |
| **Late Fusion — z-score** (tĩnh) | `0,7314 / 0,5577 / 0,5131` | **`0,7551 / 0,5716 / 0,5238`** | `0,8427 / 0,5938` | `[0,57104; 0,57209]` |
| **Early Fusion — BCE MLP** (5 ep) | `0,7638 / 0,5798 / 0,5315` | **`0,7994 / 0,6104 / 0,5599`** | `0,8838 / 0,6318` | `[0,60987; 0,61089]` |
| **Rerank — Listwise MLP** (10 ep) | `0,7656 / 0,5826 / 0,5345` | **`0,8009 / 0,6122 / 0,5618`** | `0,8859 / 0,6338` | `[0,61166; 0,61268]` |
| **In-Block Gated Residual** (10 ep) | *(đối chiếu Listwise 2b)* | **`0,8011 / 0,6122 / 0,5618`** | **`0,8870 / 0,6340`** | `[0,61166; 0,61269]` |

*(Ghi chú: `inblock_gated_3b_sbert` có giá trị cổng kích hoạt trung bình `avg_gate_activation = 0,5408`, cho thấy mạng chủ động giữ ~54% cường độ biểu diễn từ nhánh nội dung SBERT.)*

---

## 6. Kiểm định bắt cặp (`Paired Δ CI95`, bootstrap 2.000 lần, `N = 2.428.022`)

| Phép so sánh (`+SBERT − không SBERT`) | Δ HR@10 (CI95) | Δ NDCG@10 (CI95) | Thắng / Hòa / Thua (rank) |
|---|---|---|---|
| `late_rrf60_3b_sbert − late_rrf60_2b` | `+0,01198 [+0,01181; +0,01214]` | `+0,00727 [+0,00711; +0,00743]` | `32,55% / 52,23% / 15,22%` |
| `late_zscore_3b_sbert − late_zscore_2b` | `+0,02376 [+0,02349; +0,02405]` | `+0,01386 [+0,01376; +0,01398]` | `26,34% / 61,96% / 11,70%` |
| `early_mlp_3b_sbert − early_mlp_2b` | **`+0,03559 [+0,03523; +0,03595]`** | **`+0,03056 [+0,03032; +0,03081]`** | **`34,72% / 46,56% / 18,71%`** |
| `listwise_mlp_3b_sbert − listwise_mlp_2b` | **`+0,03522 [+0,03484; +0,03558]`** | **`+0,02956 [+0,02930; +0,02984]`** | **`33,69% / 46,46% / 19,84%`** |
| `inblock_gated_3b_sbert − listwise_mlp_2b` | **`+0,03549 [+0,03513; +0,03586]`** | **`+0,02956 [+0,02930; +0,02983]`** | **`34,56% / 46,16% / 19,28%`** |

---

## 7. Kết luận & lưu ý kiểm toán (RQ2 & RQ3)

1. **Trả lời dứt điểm RQ2 — CÓ, đóng góp rất mạnh:** Khi ánh xạ đúng 99,98% catalog, SBERT cải thiện có ý nghĩa thống kê trên **cả 4 kiểu fusion**. Riêng các tầng học (`Early / Listwise / In-Block Gated`) đều nhảy vọt **`+0,035` HR@10** và **`+0,030` NDCG@10** (CI95 tách rời rất xa, số user tăng hạng gần gấp đôi số user giảm hạng).
2. **So sánh với mở rộng BPR-MF:** Cùng trên tập test sạch, thêm **BPR** tăng `+0,0157` NDCG@10 (`0,5830 → 0,5987`), còn thêm **SBERT** tăng **`+0,0296` NDCG@10 (`0,5826 → 0,6122`)** — gần **gấp đôi**. Điều này khẳng định việc kết hợp **tín hiệu khác phương thức (content vs interaction)** mang lại lợi ích lớn hơn việc chỉ thêm một mô hình cộng tác khác.
3. **Nên chọn kiểu fusion nào cho SBERT?**
   - `Late tĩnh` (RRF60 / z-score) chỉ khai thác được ~1/4 đến ~1/2 tiềm năng (`+0,0073` đến `+0,0139` NDCG@10).
   - **`Listwise MLP` (`0,8009 / 0,6122`)** và **`In-Block Gated Residual` (`0,8011 / 0,6122`)** ngang nhau về NDCG@10 (cùng `0,6122`), đều vượt `Early MLP` (`0,6104`). `In-Block Gated` nhỉnh nhẹ ở `HR@10` (`0,8011` vs `0,8009`) và `HR@20` (`0,8870` vs `0,8859`), còn `Listwise MLP` gọn tham số hơn.
4. **Lưu ý kiểm toán RQ3 (cần ghi rõ trong báo cáo):**
   - `meta_text.parquet` thuộc nhánh `combined_cb_prep` tách riêng khỏi `train_reviews.parquet`, tuy nhiên nên kiểm tra/lưu lại danh sách cột thực tế của `meta_text.parquet` để xác nhận tuyệt đối không chứa `reviewText` của tập test.
   - Bản **4 nhánh (`ALS + SASRec + BPR + SBERT`)** chưa chạy; mô hình trong `model_demo/` hiện vẫn là bản 2 nhánh (`ALS + SASRec`).
