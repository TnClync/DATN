# Nhật ký chạy 5-core (run log)

Ghi lại kết quả trên **giao thức mới duy nhất**: dữ liệu 5-core **không lọc rating** (`rating_filter: null`, `2.807.579` users × `930.940` items), đánh giá trên **toàn bộ test split** (`2.807.579` users) và **toàn bộ catalog** (`930.940` items, ẩn lịch sử `train+val+test`, không dùng `1+99`).
Mọi số liệu cũ từ bản lọc `rating >= 4` và chấm `1+99` đã được loại bỏ khỏi bảng báo cáo.

## Bảng tổng hợp (Full Test Split, Full-Catalog)

| Kernel | Trạng thái | HR@5 | HR@10 | NDCG@10 | HR@20 | MRR | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| `nguynteo/datn-5core-prep` v2 | ✔ xong | — | — | — | — | — | `2.807.579` users, `930.940` items, `rating_filter: null` |
| `nguynteo/datn-5core-cf` v2 | ✔ xong | — | — | — | — | — | ALS & BPR 32-d trên `31.646.217` train interactions |
| `nguynteo/datn-5core-content-sbert` v3 | ✔ xong | — | — | — | — | — | `sbert_item_embeddings_f16.npy` (`930.940 × 768`) |
| `minhteonguyn/datn-5core-lightgcn` v5 | ✔ hợp lệ | 0.00444 | 0.00572 | 0.00405 | 0.00794 | 0.00435 | 3 lớp, 64-d, multi-neg BPR (`16` negs), GPU |
| `nguynteo/datn-5core-hagr` v6 | ⏳ đang chạy | — | — | — | — | — | đồ thị tách cạnh đích (leak-free), `recency+rating`, gate entropy, in-batch hard neg |
| `nguynteo/datn-5core-earlyfusionv3` v5 | ⏳ đang chạy | — | — | — | — | — | 262-d, hard-neg train, Stage-1 `ALS top-150 ∪ BPR top-150 ∪ SBERT top-50` |
| `minhteonguyn/datn-5core-eval-fullsplit` v6 | ⏳ đang chạy | — | — | — | — | — | chấm ALS / BPR / SBERT trên toàn bộ `2.807.579` test users |

## Chi tiết hai lần HAGR hỏng

### v1 — NaN ở eval mode
- Nguyên nhân: sequence **left padding** + `nn.TransformerEncoderLayer(norm_first=True)` + causal mask
  + `src_key_padding_mask`. Ở `train()` thì hữu hạn, ở `eval()` trả NaN cho mọi dòng có token pad
  (query ở vị trí 0 bị mask toàn bộ).
- Hệ quả: `logits` NaN → `logits > pos` luôn `False` → rank = 0 cho 98,2% user.
- Kernel chẩn đoán `nguynteo/datn-5core-hagr-diag` xác nhận: `pos_in_train = 0/5000`,
  `pos_in_seq = 0/5000` (không leak), `HR10_seq_only = 0,9834`, `CE = NaN`, gate = NaN.
- Đã sửa: right padding, self-test finite ở cả hai mode, `assert torch.isfinite(logits)` khi evaluate.

### v2 — gate sụp về popularity
- Graph map đúng và in ra log: `nodes=3.727.169`, `directed_edges=51.453.718`, `nnz` khớp.
- Nhưng: dot product của embedding khởi tạo (std 0,02, 64 chiều) ~1e-2, còn popularity là
  z-score của log count ~O(1) — lệch ~100 lần. Gate học được cách duy nhất có lợi: đặt g2 ≈ 1,
  hai nhánh kia coi như tắt. Vì thế val NDCG@10 không đổi qua epoch và test trùng popularity.
- Đã sửa: z-score từng nhánh (`s_graph`, `s_seq`, `s_pop`) **theo tập candidate** trước khi
  cộng có trọng số. z-score là biến đổi đơn điệu trong một tập candidate nên thứ hạng và
  HR/NDCG không đổi về mặt định nghĩa, nhưng trọng số gate trở nên có nghĩa.
- Thêm 2 hàng rào: pre-flight một backward thật (assert gradient > 0 ở `user_emb`, `item_emb`,
  `gate`, `seq_encoder`) và fail-fast nếu loss epoch 1 > 4,45 (uniform = ln 101 = 4,615).

## Môi trường đo được (HAGR v2, Tesla T4)

| | |
|---|---|
| Python | 3.13.16 |
| Platform | Linux-6.18.55+ x86_64, 4 CPU |
| GPU | 2 × Tesla T4, 15.360 MiB mỗi card |
| torch | 2.11.0+cu130 (CUDA 13.0) |
| numpy / pandas / scipy | 2.1.3 / 2.3.3 / 1.16.3 |
| Thời gian | 683 s (3 epoch, early stop) |
| Params | 238.617.539 |

## Quy ước

- Số chỉ được vào báo cáo khi: val đổi theo epoch, không NaN, và test không trùng khít một
  baseline đã biết một cách đáng ngờ.
- Popularity **không** nằm trong bảng so sánh (lấy từ ALS khi cần).
- Mỗi kernel lưu `*_summary.json` kèm `environment`, `val_history`, `test_protocol`,
  `graph_mapping` (nếu là model graph).
