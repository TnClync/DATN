# Báo cáo tổng hợp đánh giá & kiểm định mô hình hệ gợi ý lai (Books+Electronics)

- **Phạm vi dữ liệu:** Amazon Books + Electronics (đánh giá $1+100$, đối chiếu chính trên $N = 2.428.022$ người dùng `test` đã qua Gate Tests).
- **Mô hình đề xuất (Proposed):** **Two-Stage Hybrid Reranker** (`ALS` + `SASRec` + `SBERT` $\rightarrow$ `RerankMLP` trên đặc trưng nội bộ từng ứng viên: `score`, `z-score per-user`, `rank norm per-user`).
- **Nguyên tắc liêm chính số liệu:** Tách bạch bảng chính, bảng ablation (`prefix N = 500.000` / lát cắt đối chứng), bảng tham chiếu/checkpoint phụ, và bảng Quarantine/Error Analysis; không gộp chung `CI95` của lát cắt với toàn bộ tập test.

---

## 0. Lý do chọn mô hình đề xuất (Model Selection Rationale)

Lựa chọn **Two-Stage Hybrid Reranker (`ALS + SASRec + SBERT` $\rightarrow$ `RerankMLP`)** dựa trên 5 tiêu chí thực nghiệm và kỹ thuật:

1. **Hiệu quả vượt trội trên các mốc đã qua kiểm định:** Trong nhóm sạch đã vượt Gate Tests, `RerankMLP` đạt `Hit@10 = 0,8825` và `NDCG@10 = 0,7414`, bỏ xa hai nhánh đơn lẻ mạnh nhất là `ALS` (`0,6886` / `0,5349`) và `SASRec` (`0,6499` / `0,4291`).
2. **Tách biệt được tác động phi tuyến khỏi chuẩn hóa:** Trên cùng lát cắt đối chứng, `RerankMLP` vượt `LinearBaseline` (`0,8656` / `0,7032`) trên cùng bộ đặc trưng `[score, z, rank]`, cho thấy phần tăng không chỉ đến từ chuẩn hóa theo từng người dùng.
3. **Bù trừ tự nhiên giữa 3 tín hiệu & khắc phục giới hạn trộn tĩnh:** `SBERT` xếp hạng độc lập rất yếu (`0,1076`), và thêm `0,10 * SBERT` vào công thức tĩnh (`zscore`, `rrf60`) làm giảm nhẹ điểm; `softmax` thậm chí thua `ALS` ($\Delta\text{NDCG@10} = -0,1128$) do lệch biên độ logit. Reranker học trọng số ngữ cảnh thay vì ép một quy tắc cố định.
4. **Chi phí tái lập & vận hành hợp lý:** Không cần huấn luyện lại toàn bộ backbone khi tinh chỉnh tầng hợp nhất; checkpoint reranker gọn nhẹ (đối chiếu với `ef_mlp_sbert_2gpu_best.pt` $\approx 14,6\text{ KB}$, cấu trúc $9 \rightarrow 64 \rightarrow 32 \rightarrow 1$), phù hợp quy trình offload/kiểm chứng trên Kaggle.
5. **Tuân thủ nghiêm ngặt chống rò rỉ (anti-leak & numerical hygiene):** Các mốc đạt $\approx 0,98\text{--}0,99$ (`sasrec_sbert_scratch_2gpu`, `hybrid_sasrec_als`) bị từ chối làm model đề xuất vì chưa chứng minh được tính bất biến chống leak; các bản `recheck`/`FIXED` bị loại do `nan_rows`, `nan_sas_batches = 297`, hoặc lệch `state_dict` (`missing/unexpected_count = 26`).

| Ứng viên / Nhóm | Quyết định | Lý do chính |
|---|---|---|
| `RerankMLP` (`ALS+SASRec+SBERT`) | **Chọn làm Proposed** | Điểm cao nhất trong nhóm sạch, vượt `LinearBaseline`, `CI95` dương chắc chắn (cần chốt `val -> test` độc lập ở bản in cuối) |
| `rrf60_als_sas` / `rank_als_sas` | **Chọn làm Baseline trộn tĩnh** | Tốt nhất không cần train (`NDCG@10 = 0,5356` / `0,5333` trên `500k`), dùng làm mốc chi phí/độ phức tạp |
| `ALS` / `SASRec` / `SBERT` | **Chọn làm Single-branch Baseline** | Phủ đủ 3 góc nhìn CF, Sequential, Content trên toàn bộ `2.428.022` user |
| `ef_mlp_sbert_2gpu_best.pt` / `early_mlp_5ep` | **Phụ lục / Tham chiếu** | Có giá trị đối chứng kiến trúc & lịch sử (bao gồm mốc tham chiếu `early_mlp_5ep` `0,7840` / `0,6507`), nhưng chưa đồng nhất mặt bằng đánh giá cuối |
| `sasrec_sbert_scratch_2gpu`, `hybrid_sasrec_als`, `recheck*`, `FIXED` | **Loại khỏi bảng chính (Quarantine)** | Rủi ro leak ($\approx 0,99$) hoặc lỗi số học/checkpoint (`NaN`, lệch khóa `state_dict`) |

---

## 1. Bảng chính — Baseline đơn lẻ & mô hình đề xuất (Verified)

> Ghi chú: `ALS`, `SASRec`, và `SBERT` là kết quả full `test` ($N = 2.428.022$). `RerankMLP` hiện báo cáo trên lát cắt `test` (`within-test split`) kèm $\Delta\text{NDCG@10}$ paired bootstrap `CI95`; trước khi khóa bản in cuối, thay bằng quy trình `val -> test` độc lập sau khi đồng bộ index.

| Hạng / Vai trò | Mô hình / Nhánh | Phạm vi đánh giá | Hit@10 | NDCG@10 | $\Delta\text{NDCG@10}$ vs ALS (CI95) | $\Delta\text{NDCG@10}$ vs SAS (CI95) | Trạng thái |
|---|---|---|---:|---:|---:|---:|---|
| **Proposed** | `RerankMLP` (`ALS + SASRec + SBERT` $\rightarrow$ MLP) | Test slice (within-test) | **0,8825** | **0,7414** | +0,2371 [+0,2361, +0,2381] | +0,1519 [+0,1509, +0,1529] | Verified (chờ chốt `val -> test`) |
| **Baseline CF** | `ALS` (`als_implicit_cpu_aligned`) | Full test (`2.428.022`) | 0,6886 | 0,5349 | — | — | Verified |
| **Baseline Seq** | `SASRec` (`sasrec_2gpu_subproc`) | Full test (`2.428.022`) | 0,6499 | 0,4291 | — | — | Verified |
| **Baseline Content** | `SBERT` (`sbert_test_scores_fp16`) | Full test (`2.428.022`) | 0,1076 | 0,0503 | — | — | Verified (tín hiệu bổ trợ) |

---

## 2. Bảng Ablation — Trộn tĩnh, đối chứng tuyến tính & kiểm định CI95

> Ghi chú: Nhóm trộn tĩnh đánh giá trên `prefix N = 500.000` của tập `test` (không huấn luyện lại backbone). `LinearBaseline` đối chiếu trên cùng lát cắt với `RerankMLP` để tách tác động của chuẩn hóa khỏi phi tuyến.

| Biến thể / Công thức | Loại | Hit@10 | NDCG@10 | $\Delta\text{NDCG@10}$ vs ALS (CI95) | $\Delta\text{NDCG@10}$ vs SAS (CI95) | Kết luận |
|---|---|---:|---:|---:|---:|---|
| `als` (prefix 500k) | Baseline CF | 0,6218 | 0,4639 | — | — | Mốc đối chiếu lát cắt |
| `sas` (prefix 500k) | Baseline Seq | 0,5411 | 0,3494 | — | — | Mốc đối chiếu lát cắt |
| `sbert` (prefix 500k) | Baseline Content | 0,1056 | 0,0498 | — | — | Mốc đối chiếu lát cắt |
| `softmax_als_sas` | Trộn tĩnh | 0,5443 | 0,3511 | -0,1128 [-0,1144, -0,1113] | +0,0017 [+0,0016, +0,0018] | Thua ALS (lệch biên độ logit) |
| `zscore_als_sas_sbert` | Trộn tĩnh | 0,6492 | 0,5082 | +0,0443 [+0,0436, +0,0449] | +0,1588 [+0,1574, +0,1602] | Dương chắc chắn, kém `RRF60` |
| `zscore_als_sas` | Trộn tĩnh | 0,6513 | 0,5094 | +0,0455 [+0,0449, +0,0462] | +0,1600 [+0,1586, +0,1615] | Dương chắc chắn |
| `rrf60_als_sas_sbert` | Trộn tĩnh | 0,6641 | 0,5280 | +0,0641 [+0,0631, +0,0652] | +0,1786 [+0,1772, +0,1800] | Cộng `SBERT` tĩnh giảm nhẹ |
| `rank_als_sas` | Trộn tĩnh | 0,6664 | 0,5333 | +0,0694 [+0,0684, +0,0705] | +0,1839 [+0,1825, +0,1854] | Rất mạnh, không cần train |
| **`rrf60_als_sas`** | **Trộn tĩnh tốt nhất** | **0,6661** | **0,5356** | **+0,0717 [+0,0707, +0,0727]** | **+0,1862 [+0,1848, +0,1876]** | Tốt nhất trong nhóm tĩnh |
| `LinearBaseline` (`[score, z, rank]`) | Tuyến tính (test slice) | 0,8656 | 0,7032 | — | — | Bị `RerankMLP` (0,8825 / 0,7414) vượt |

---

## 3. Bảng tham chiếu & checkpoint bổ sung

| Tên / Artifact | Dạng lưu | Ghi chú kỹ thuật | Vị trí trong khóa luận |
|---|---|---|---|
| `ef_mlp_sbert_2gpu_best.pt` | `.pt` ($\approx 14,6\text{ KB}$) | Kiến trúc $9 \rightarrow 64 \rightarrow 32 \rightarrow 1$ (`model_state_dict`), khớp 3 nguồn $\times$ 3 đặc trưng | Phụ lục kiến trúc reranker |
| `als_torch_2gpu` | `.npy` + `.json` | Factor 2-GPU (`user`/`item` factors) | Đối chiếu chéo với `implicit_cpu` |
| `sasrec_inblock_ablation` (`ep1`, `ep2`) | `.pt` ($\approx 228\text{ MB}$/file) | Ablation tiến độ huấn luyện 1–2 epoch | Phụ lục hội tụ |
| `fusion_benchmark_no_sbert`, `fusion_ablation_extra` | `.json` / `.md` | Báo cáo ablation cũ (`rank`, `zscore`, `rrf`) | Đối chiếu lịch sử |
| `hybrid_late_fusion` | `.json` | `val_grid` ở $n = 50.000$ | Không trộn trực tiếp với `test` $2,43\text{M}$ |
| `early_fusion_exp` (`early_mlp_5ep`) | `.json` | Mốc tham chiếu cũ (`0,7840` / `0,6507`), từng bị gắn cờ kiểm tra | Đối chiếu có chú thích |

---

## 4. Bảng Quarantine / Error Analysis

| Nhóm / Artifact | Triệu chứng / Cờ lỗi | Lý do loại khỏi bảng chính | Mục báo cáo |
|---|---|---|---|
| `sasrec_recheck_exact` | `nan_rows` trên toàn bộ `test` | Trọng số hỏng/diverge trong quá trình huấn luyện | Error Analysis (số học) |
| `sasrec_recheck_clean` | `missing/unexpected_count = 26` | Lệch tên khóa `state_dict` khi nạp lại | Error Analysis (tái lập) |
| `late_fusion_als_sasrec_FIXED` | `nan_sas_batches = 297` | Tràn/NaN ở nhánh SASRec khi chạy `fp16` | Error Analysis (precision) |
| `hybrid_sasrec_als` | Lệch mạnh baseline `sasrec_only` | Không đồng nhất mặt bằng đánh giá | Quarantine |
| `sasrec_sbert_scratch_2gpu` (`best.pt`, `last.pt`) | Chỉ số chạm $\approx 0,98\text{--}0,99$ | Chưa xác minh chống rò rỉ thứ tự/candidate/split | Quarantine (anti-leak) |

---

## 5. Ghi chú kiểm soát `val` & nguồn file đối chứng

- **Lệch kích thước `val` hiện tại:** `als_val_scores_fp16.npy` `(50000, 101)`, `sasrec_val_scores_fp16.npy` `(50000, 101)`, `sbert_val_scores_fp16.npy` `(2428022, 101)`.
- **File kết quả đã sinh trong `/kaggle/working/clean_eval_v1/`:**
  - `clean_audit_results.json`
  - `remaining_models_audit.json`
  - `final_verification_check.json`
  - `hybrid_variants_recheck.json`
  - `ci95_static_fusions_audit.json`