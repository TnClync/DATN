# Báo cáo đánh giá mô hình gợi ý lai (Books + Electronics)

> Cập nhật: 21/12/2026. Báo cáo này chỉ dùng các số có file nguồn sạch. Các số cũ bị lỗi được liệt kê ở mục 7 để tránh dùng nhầm.

## 1. Kết luận

Mô hình được chọn là **`listwise_mlp_10ep`** (model tốt nhất theo NDCG@10, có CI95): MLP listwise gộp điểm ALS và SASRec (9 đặc trưng), học trên tập `val`, chấm trên `test` đúng **một lần**. Không dùng SBERT.

**Quy tắc chốt:** chọn model có NDCG@10 cao nhất trong nhóm có giao thức sạch (`val->test`, không leak, cùng candidate matrix). `listwise_mlp_10ep` đạt 0,5830 (cao nhất). `early_mlp` 5ep (6 feature) đạt 0,5794, bão hòa (5→20 epoch chỉ +0,0008 NDCG@10 trên val) và kém hơn +0,0035 NDCG@10 (CI95 [+0.00345,+0.00363]).

**Kết quả trên test sạch (N = 2.428.022 user, giao thức 1+100, cùng ma trận ứng viên):**

| Mô hình | Hit@5 | NDCG@5 | Hit@10 | NDCG@10 | Hit@20 | NDCG@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALS (CF baseline) | 0,6105 | 0,5098 | 0,6887 | 0,5351 | 0,7671 | 0,5549 | 0,4971 |
| SASRec (sequence baseline, 1-head) | 0,5876 | 0,4512 | 0,7070 | 0,4899 | 0,8112 | 0,5164 | 0,4220 |
| Trộn tĩnh tốt nhất (`zscore_als_sas`, α=0,25) | 0,6328 | 0,5233 | 0,7222 | 0,5522 | 0,8059 | 0,5735 | 0,5090 |
| `early_mlp` (6 feat, 5ep, bão hòa) | 0,6697 | 0,5488 | 0,7641 | 0,5794 | 0,8467 | 0,6004 | 0,5309 |
| **`listwise_mlp_10ep` (chốt, tốt nhất)** | **0,6724** | **0,5521** | **0,7661** | **0,5830** | **0,8485** | **0,6030** | **0,5342** |

**Mức cải thiện (NDCG@10, listwise):** +0,0308 so với trộn tĩnh tốt nhất; +0,0479 so với ALS; +0,0930 so với SASRec; +0,0035 so với `early_mlp` 5ep.

Nguồn: `Kaggle/outputs/fusion_clean_report.json` (ALS/MLP), `Kaggle/outputs/sasrec_clean_check.json` (SASRec khớp checkpoint), tính lại `zscore_als_sas` từ hai mảng điểm sạch.

## 2. Dữ liệu và giao thức đánh giá

- Dữ liệu: Amazon Reviews 2023, hai domain **Books + Electronics**.
- Split: dùng `prepped_Books_Electronics_m0.npz` (`tr_flat/tr_off`, `va_flat/va_off`, `te_flat/te_off`, `eval_users`).
- Giao thức: **1+100** (1 item đúng + 100 negative), đánh giá ranking theo Hit@K / NDCG@K / MRR.
- Tập đánh giá chính: `N = 2.428.022` user test.
- Tập học fusion: `N = 50.000` user val (index từ `sasrec_val_idx.npy`), **không dùng test để fit**.
- Test chỉ được chấm **một lần** sau khi fit trên val.

## 3. Cơ sở chọn model

### 3.1. Cơ sở lý thuyết

| Quyết định | Cơ sở | Nguồn |
|---|---|---|
| Dùng ALS cho implicit feedback | ALS tối ưu hóa tương tác ngầm (xem/mua) thay vì rating tường minh; phù hợp dữ liệu Books+Electronics | Hu, Koren & Volinsky, ICDM 2008 |
| Dùng SASRec cho chuỗi hành vi | Self-attention chọn item gần đây có ảnh hưởng đến item tiếp theo; paper cũng dùng đánh giá sampled 100 negatives | Kang & McAuley, ICDM 2018 |
| Lai CF + sequence | Hai nguồn tín hiệu khác loại bù điểm yếu nhau (hybrid recommender) | Burke, UMUAI 2002 |
| Gộp ở tầng rerank học được | Two-stage: backbone sinh điểm ứng viên, tầng sau học cách xếp hạng lại từ đặc trưng đầu ra | Covington et al., RecSys 2016 |
| Đánh giá bằng HR@K/NDCG@K/MRR | HR đo hit top-K; NDCG phạt vị trí thấp hơn (gain chiết khấu theo log2) | Järvelin & Kekäläinen, TOIS 2002 |

### 3.2. Cơ sở thực nghiệm trên dữ liệu này

| Quan sát | Số liệu | Hệ quả |
|---|---:|---|
| ALS mạnh NDCG, yếu chuỗi | NDCG@10 0,5351; Hit@10 0,6887 | Cần thêm tín hiệu sequence |
| SASRec mạnh Hit, yếu NDCG | Hit@10 0,7070; NDCG@10 0,4899 | Cần thêm tín hiệu CF |
| Trộn tĩnh đã có lợi | `zscore_als_sas` NDCG@10 0,5522 (> cả hai baseline) | Xác nhận hai tín hiệu bổ sung nhau |
| MLP học được tốt hơn công thức cố định | `early_mlp_clean` NDCG@10 0,5794 (+0,0274 so với static) | Chọn learned fusion |
| LGBM/listwise nhỉnh nhỏ | 0,5823–0,5830 (+0,0029–0,0035 vs early_mlp, CI95 không chạm 0) | Giữ `early_mlp` demo vì gọn/ít feature; ghi nhận LGBM/listwise là upper-bound nhẹ |
| SBERT gần random | NDCG@10 0,0503; cộng vào static làm giảm điểm | Loại SBERT khỏi model chốt |

### 3.3. Cơ sở giao thức (để số đáng tin)

- **Không train trên test:** fit reranker trên val, chấm test 2.428.022 một lần (`fusion_clean.py`).
- **Tập val dùng khi fit reranker:** đã chạy lại với `USE_FULL_VAL=True`: fit trên toàn bộ tập val (2.428.022 user, history=`tr_flat`), sau đó chấm trên toàn bộ tập test (2.428.022 user) đúng 1 lần. Kết quả test đổi rất ít so với run fit trên 50k val subset (NDCG@10 0,5794 vs 0,5796).
- **Không leak target:** history test = `tr+va`, không chứa `te` ground truth; kiểm tra `gt_in_history = 0,15%` (repeat purchase).
- **Cùng candidate matrix:** ALS chấm trên đúng file ứng viên của SASRec (`sasrec_clean_test_cands_i32.npy`).
- **SASRec khớp checkpoint:** HR@10 0,706960 = 0,706960; NDCG@10 0,489926 = 0,489926 (`sasrec_clean_check.json`).
- **Số cũ bị loại có lý do:** mục 7 ghi rõ leak `te_flat`, train-on-test 80/20, NaN rank=1.

## 4. Kiến trúc và cách huấn luyện

### 4.1. Feature

Mỗi cặp (user, ứng viên) có 6 đặc trưng:

```text
sas_z      = z-score điểm SASRec trong 101 ứng viên của user
als_z      = z-score điểm ALS trong 101 ứng viên của user
sas_rank   = rank chuẩn hóa của SASRec
als_rank   = rank chuẩn hóa của ALS
delta_rank = sas_rank - als_rank
prod_rank  = sas_rank * als_rank
```

Không dùng SBERT, không dùng user/item embedding thô.

### 4.2. Mạng và tối ưu

```text
Linear(6, 32) -> GELU -> Linear(32, 1)
```

- Optimizer: AdamW (`lr=1e-3`, `weight_decay=1e-4`)
- Epoch: 5
- Loss: BCEWithLogitsLoss (mẫu positive + 1 negative/user trong batch huấn luyện)
- Seed: 42
- Checkpoint: `Kaggle/outputs/early_mlp_clean_state.pt` (~3,7 KB)

### 4.3. Quy trình sinh điểm sạch

1. **SASRec test/val** (`Kaggle/outputs/score_sasrec_clean.py`):
   - Load checkpoint `best_sasrec_Books_Electronics_1plus100_full.pt` (`num_heads=1`, `d_model=64`, `num_blocks=2`, `seq_len=50`).
   - History test = `tr_flat + va_flat` (không dùng `te_flat`).
   - Candidate 1+100, seed `2027`, loại item đã thấy (`tr + va + te_prev`), đúng logic `Eval1Plus100Dataset`.
   - Ghi `sasrec_clean_test_scores_fp16.npy`, `sasrec_clean_test_cands_i32.npy`.
2. **ALS test/val** (`Kaggle/outputs/fusion_clean.py`):
   - Chấm ALS trên **chính file ứng viên** của SASRec.
   - Map candidate 1-based sang factor row 0-based: `V[candidate - 1]`.
3. **Fit MLP trên val, chấm test một lần**:
   - Fit trên toàn bộ tập val (2.428.022 user, `USE_FULL_VAL=True`), chấm toàn bộ tập test (2.428.022 user) 1 lần.

### 4.4. Thông số huấn luyện

**SASRec** (`best_sasrec_Books_Electronics_1plus100_full.pt`):

| Tham số | Giá trị |
|---|---|
| Domains | Books, Electronics |
| `num_items` | 930,677 |
| `seq_len / d_model / num_blocks / num_heads / dropout` | 50 / 64 / 2 / 1 / 0.2 |
| `batch_size` | 1024 |
| `epochs` max | 50 (best epoch 6, `val HR@10=0.74206`) |
| `lr / weight_decay` | 0.001 / 0.0001 |
| `eval_seed / seed` | 2026 / 42 |
| `num_neg_eval` | 100 (1+100) |

**ALS** (`minhteonguyn/train-als-datn-combined`, model `ALS_implicit_cpu_aligned`):

| Tham số | Giá trị |
|---|---|
| Domains | Books, Electronics |
| `factors` | 64 |
| `regularization` | 0.05 |
| `iterations` max | 40 (`EVAL_EVERY=5`, `PATIENCE=3`) |
| `use_gpu` | False (implicit ALS CPU) |
| `seed` | 42 |
| `num_neg_eval` | 100 (1+100) |

**Đối chứng gọn (`early_mlp` 6 feat, 5ep, bão hòa)**:

| Tham số | Giá trị |
|---|---|
| Input | 6 đặc trưng (ALS/SASRec z-score + rank + diff + product) |
| Mạng | Linear(6,32) → GELU → Linear(32,1) |
| Optimizer | AdamW (`lr=1e-3`, `weight_decay=1e-4`) |
| Epochs | 5 |
| Train / test | fit toàn bộ val 2.428.022 user → chấm test 2.428.022 user (1 lần) |
| Seed | 42 |

**Các reranker khác (đã thử, không chọn)**:

| Mô hình | Input | Thông số chính | Fit | Test HR@10 / NDCG@10 |
|---|---|---|---|---:|
| `rrf60_grid_a0.2` | rank ALS/SASRec (RRF k=60) | grid `a` trên val, chọn `a=0.2` (SASRec weight) | val 50k (grid) | 0,7093 / 0,5477 |
| `listwise_mlp_10ep_9feat` | 9 đặc trưng (z, rank, RRF60, gap, product, log(hist)) | Linear(9,64)→GELU→Dropout(0.1)→Linear(64,1), Listwise CE, AdamW lr=1e-3 wd=1e-4, batch 512, 10 epoch, seed 42 | val 50k | 0,7649 / 0,5814 |
| `lgbm_reranker_9feat_15kval` | 9 đặc trưng như trên | LGBMRanker, `n_estimators=120`, `learning_rate=0.05`, `num_leaves=31`, `random_state=42` | 15k mẫu val | 0,7652 / 0,5813 |

Ghi chú: LGBM/listwise chỉ nhỉnh +0,0017–0,0019 NDCG@10 so với `early_mlp_clean` nhưng fit trên subset val (không phải full val) và chưa có CI95; không đủ căn cứ chọn thay. Static fusion (`zscore_als_sas`) không có tham số học.

### 4.5. Kiểm tra bão hòa (epoch)

Probe trên **val** (không dùng test) để xem train thêm epoch có lợi không.

**`early_mlp` (6→32→1, BCE pointwise, probe val):**

| Epoch | Val NDCG@10 |
|---:|---:|
| 1 | 0,6263 |
| 5 | 0,6327 |
| 10 | 0,6329 |
| 20 | 0,6335 |

**`listwise_mlp_10ep` (9→64→1, listwise CE, probe 200k val: 160k train / 40k eval):**

| Epoch | Val HR@10 | Val NDCG@10 |
|---:|---:|---:|
| 1 | 0,8037 | 0,6311 |
| 2 | 0,8045 | 0,6322 |
| 3 | 0,8048 | 0,6326 |
| 5 | 0,8051 | 0,6331 |
| 7 | 0,8054 | 0,6332 |
| 10 | 0,8054 | 0,6334 |

Nhận xét:
- `early_mlp` bão hòa sớm: 5→20 chỉ +0,0008 NDCG@10.
- `listwise_mlp_10ep` cũng bão hòa: 5→10 chỉ +0,0003 NDCG@10; gain chính ở epoch 1→3.
- Hai họ model đều hội tụ quanh ~0,633 NDCG@10 trên probe val; train thêm epoch không cho cải thiện đáng kể.
- Kết luận: **model đã bão hòa**. Chốt `listwise_mlp_10ep` (10 epoch) là đủ.

## 5. Kiểm tra "không lỗi"

| Kiểm tra | Kết quả | Nguồn |
|---|---|---|
| Split SASRec đúng | `test_hist = tr+va`, `test_gt = te[-1]`, positive không nằm trong history | `/home/clyde/Downloads/sasrec-paper(3).ipynb` |
| SASRec chấm lại khớp checkpoint | HR@10 0,706960 vs 0,706960; NDCG@10 0,489926 vs 0,489926 | `Kaggle/outputs/sasrec_clean_check.json` |
| Không leak target vào history | `gt_in_history = 3.538 / 2.428.022 = 0,15%` (repeat purchase trong dữ liệu) | `sasrec_clean_check.json` |
| Không train trên test | Fit trên full val (2.428.022), chấm full test (2.428.022) 1 lần | `Kaggle/outputs/fusion_clean.py`, `fusion_clean_report.json` |
| Cùng ma trận ứng viên | ALS đọc `sasrec_clean_test_cands_i32.npy` | `fusion_clean.py`, `clean_model_verification.json` |
| NaN/Inf | 0 ở SASRec/ALS test+val | `clean_model_verification.json` |
| Shape | test/val `(2.428.022,101)` | `clean_model_verification.json` |
| SBERT | Không dùng (random, lệch shape) | mục 3.3 |

Kết luận kiểm tra: **không phát hiện lỗi làm sai số của model chốt**.

### 5.1. Xác nhận Kaggle kernel v5 (clean rerank 2-GPU)

Nguồn: `Kaggle/outputs/kaggle_v5_clean_rerank_report.json` (kernel `minhteonguyn/clean-rerank-2gpu-als-sasrec`, v5, GPU T4 x2).

| Model (v5 Kaggle, full test) | HR@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| SASRec | 0.7070 | 0.4900 | 0.4342 |
| ALS aligned | 0.6887 | 0.5351 | 0.4971 |
| `early_mlp_clean` | 0.7626 | 0.5765 | 0.5276 |
| `listwise_mlp_clean` (full val) | 0.7651 | 0.5814 | 0.5331 |
| `lgbm_reranker_clean` (200k val) | 0.7662 | 0.5822 | 0.5339 |

- Xác nhận v5: ALS/SASRec khớp local sạch (v4 lỗi ALS lệch mapping 0.5601/0.3842 đã sửa bằng `minhteonguyn/als-sasrec` aligned factors).
- `early_mlp_clean` v5 thấp hơn local 0.0029 NDCG (0.5765 vs 0.5794), có thể do dao động GPU/nondeterminism; vẫn vượt static 0.5522.
- Listwise/LGBM nhỉnh hơn early_mlp trong run v5; bootstrap 2000 lần (local) cho thấy delta NDCG@10 có ý nghĩa thống kê nhưng nhỏ (+0,0035 listwise, +0,0029 LGBM vs early_mlp). Do đó chốt `listwise_mlp_10ep` (tốt nhất).

### 5.2. So sánh model và lựa chọn

| Model | Nguồn tín hiệu | HR@10 | NDCG@10 | MRR | Nhận xét |
|---|---|---:|---:|---:|---|
| ALS | CF | 0.6887 | 0.5351 | 0.4971 | baseline 1 |
| SASRec | sequential | 0.7070 | 0.4900 | 0.4342 | baseline 2 |
| `zscore_als_sas` | static fusion | 0.7222 | 0.5522 | 0.5090 | không học |
| `early_mlp` (6 feat, 5ep) | ALS+SASRec, 6 feat | 0.7641 | 0.5794 | 0.5309 | gọn, bão hòa |
| **`listwise_mlp_10ep` (demo/chốt, tốt nhất)** | ALS+SASRec, 9 feat | **0.7661** | **0.5830** | **0.5342** | NDCG@10 cao nhất, CI95 vượt early_mlp |
| `lgbm_reranker` | ALS+SASRec, 9 feat | 0.7662 | 0.5823 | 0.5342 | nhỉnh early_mlp, kém listwise nhẹ |

**Kết luận chọn model:** chọn **`listwise_mlp_10ep`** (tốt nhất theo NDCG@10). `early_mlp` 5ep chỉ là baseline gọn nhưng bão hòa và thấp hơn +0.0035 NDCG@10.

**Bão hòa:** đã bão hòa. Probe val cho thấy `early_mlp` 5→20 chỉ +0,0008 NDCG@10; `listwise_mlp_10ep` 5→10 chỉ +0,0003. Họ reranker ALS+SASRec hội tụ quanh trần ~0,581–0,583 trên test sạch, nên train thêm epoch không tăng đáng kể.

## 6. Ablation / đối chứng

### 6.1. Trộn tĩnh trên test sạch (cùng candidate matrix)

| Biến thể | Hit@5 | NDCG@5 | Hit@10 | NDCG@10 | Hit@20 | NDCG@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rank_als_sas` α=0,25 | 0,6361 | 0,5251 | 0,7180 | 0,5516 | 0,7896 | 0,5698 | 0,5086 |
| `zscore_als_sas` α=0,25 | 0,6328 | 0,5233 | 0,7222 | 0,5522 | 0,8059 | 0,5735 | 0,5090 |
| `rrf60_equal` | 0,6346 | 0,5184 | 0,7243 | 0,5476 | 0,8185 | 0,5711 | 0,5033 |
| **`early_mlp_clean` (fit toàn bộ val)** | **0,6697** | **0,5488** | **0,7641** | **0,5794** | **0,8467** | **0,6004** | **0,5309** |

### 6.2. Reranker mạnh hơn trên cùng input sạch

Các model này được fit trên cùng 50.000 val và chấm cùng 2.428.022 test sạch:

| Mô hình | Hit@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| `rrf60_grid_a0.2` (static, chọn α trên val) | 0,7093 | 0,5477 | 0,5065 |
| `early_mlp_clean` (6 feat, 5 epoch, fit toàn bộ val) | 0,7641 | 0,5794 | 0,5309 |
| `listwise_mlp_10ep` (9 feat + hist_len, 50k val subset) | 0,7649 | 0,5814 | 0,5332 |
| `lgbm_reranker` (9 feat, 15k val subset) | 0,7652 | 0,5813 | 0,5331 |

Nguồn: `Kaggle/outputs/fusion_clean_report.json` (early_mlp_clean fit toàn bộ val), `Kaggle/outputs/extra_rerankers_clean.json` (listwise/LGBM fit trên val subset).

LGBM/listwise nhỉnh hơn `early_mlp_clean` khoảng +0,0019 NDCG@10 (nhỏ, chưa bootstrap CI; listwise/LGBM chưa rerun với fit trên toàn bộ tập val). Gain chính vẫn đến từ gộp ALS+SASRec sạch; bản đơn giản `early_mlp_clean` vẫn là lựa chọn gọn, dễ giải thích.

### 6.3. CI95 trên test sạch (bootstrap 2000 lần, N=2.428.022)

Nguồn: `Kaggle/outputs/ci95_clean_models.json`.

| Mô hình | Hit@10 | NDCG@10 | CI95 NDCG@10 |
|---|---:|---:|---:|
| ALS | 0,6887 | 0,5351 | [0,53454, 0,53563] |
| SASRec | 0,7070 | 0,4900 | [0,48953, 0,49052] |
| `zscore_als_sas` (static) | 0,7222 | 0,5522 | [0,55170, 0,55276] |
| `early_mlp` (6 feat, 5ep) | 0,7641 | 0,5794 | [0,57890, 0,57990] |
| `listwise_mlp_10ep` (full val) | 0,7661 | 0,5830 | [0,58244, 0,58346] |
| `lgbm_reranker` (200k val) | 0,7662 | 0,5823 | [0,58185, 0,58284] |

Delta NDCG@10 của `early_mlp_clean` (bootstrap):
- so với ALS: **+0,04433** (CI95 [+0,04410, +0,04455])
- so với SASRec: **+0,08938** (CI95 [+0,08902, +0,08973])
- so với `zscore_als_sas`: **+0,02718** (CI95 [+0,02699, +0,02738])

Delta NDCG@10 so với `early_mlp_clean`:
- `listwise_mlp_10ep`: **+0,00354** (CI95 [+0,00345, +0,00363])
- `lgbm_reranker`: **+0,00292** (CI95 [+0,00282, +0,00303])

Các khoảng CI95 không chạm 0; mức cải thiện có ý nghĩa thống kê trên mẫu test này. LGBM/listwise nhỉnh hơn early_mlp nhưng chênh nhỏ.

### 6.4. Prefix 500k (tham chiếu cũ)

Nguồn `Kaggle/clean_eval_v1/ci95_static_fusions_audit.json`: `zscore_als_sas` +0,0455 NDCG@10 so với ALS (CI95 [+0,0449, +0,0462]); `rrf60_als_sas` +0,0717 [+0,0707, +0,0727]. Mặt bằng này thấp hơn vì ALS prefix chỉ 0,4639; chỉ dùng để đối chứng xu hướng.

## 7. Kết quả không dùng làm kết luận

### 7.1. Lỗi leak/mismatch SASRec cũ

Pipeline cũ (`sasrec_worker_subproc.py` + cell 15 `als-sasrec(4).ipynb`) truyền `te_flat` làm history test; phần tử cuối của `te_flat` là positive. 100% user có đáp án trong input (93,9% chỉ có đúng 1 item đó). Worker còn dùng `N_HEADS=2` trong khi checkpoint train 1 head.

Hệ quả: SASRec cũ 0,6499/0,4291 và mọi fusion dựa trên nó (`0,6364`, `0,6406`, `0,6507`, `0,7414`) **vô hiệu**.

### 7.2. Run `Kaggle/samplemodel` (notebook mới)

Run này không leak target, nhưng history test sai (chỉ `va_flat`, thiếu `tr`, mean length 1,06). Kết quả thấp hơn bản sạch:

| Model (samplemodel, input SASRec sai) | Hit@10 | NDCG@10 |
|---|---:|---:|
| SASRec | 0,6068 | 0,3996 |
| rrf60_equal | 0,7042 | 0,5422 |
| early_mlp_5ep | 0,7299 | 0,5651 |
| lgbm_reranker | 0,7687 | 0,5980 |
| listwise_mlp_10ep | 0,7450 | 0,5801 |

Không đưa 0,5980/0,5801 vào kết luận: input SASRec sai. Đã train lại trên mảng sạch (mục 6.2): LGBM 0,5813 / listwise 0,5814 NDCG@10, chỉ nhỉnh `early_mlp_clean` (+0,0017).

### 7.3. Các model lịch sử / khác giao thức

| Model | Trạng thái | Lý do |
|---|---|---|
| ALS 0,6578 / BPR 0,5397 / SASRec 0,4882 (cũ) | Tham chiếu lịch sử | Khác lần chạy/protocol; thay bằng số sạch hiện tại |
| gSASRecHybrid / Two-Tower (n=20.000, HR@10 ~0,098) | Không dùng | Nhỏ và gần random |
| NeuMF/DCN/AutoInt/MultiAffinity/ResidualCascade/EarlyFusionV3 | Tham chiếu thử nghiệm | Chưa cùng protocol 1+100 + cùng scale 2,4M |
| inblock_sasrec_ep20 (0,3490) | Ablation âm | Model khác, không phải model chốt |

## 8. Hạn chế

1. **0,15% repeat-purchase**: 3.538 user có item đích xuất hiện lại trong history `tr+va`; giữ nguyên để khớp định nghĩa checkpoint, ảnh hưởng toàn test ~1e-5.
2. **Val distribution khác test** (ALS val 0,5953 vs test 0,5351) do khác thời đoạn; test chỉ chấm 1 lần nên không leak tuning.
3. **LGBM/listwise nhỉnh hơn early_mlp (có ý nghĩa thống kê)**: +0,00354 NDCG@10 (CI95 [+0,00345,+0,00363]) cho listwise full-val và +0,00292 (CI95 [+0,00282,+0,00303]) cho LGBM 200k-val so với early_mlp 5ep. Vì vậy chốt **listwise_mlp_10ep** (tốt nhất). `early_mlp` 5ep chỉ là baseline gọn/bão hòa.
4. SBERT bị loại khỏi model chốt; nếu có embedding content chất lượng hơn và căn chỉnh val/test đúng shape thì mới nên thử lại.

## 9. Tài liệu tham khảo

- Hu, Y., Koren, Y., & Volinsky, C. (2008). *Collaborative Filtering for Implicit Feedback Datasets*. IEEE ICDM.
- Kang, W.-C., & McAuley, J. (2018). *Self-Attentive Sequential Recommendation*. IEEE ICDM.
- Burke, R. (2002). *Hybrid Recommender Systems: Survey and Experiments*. User Modeling and User-Adapted Interaction.
- Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations*. RecSys. (dẫn cho ý two-stage/reranking trên đặc trưng ứng viên)
- Järvelin, K., & Kekäläinen, J. (2002). *Cumulated Gain-Based Evaluation of IR Techniques*. ACM TOIS.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT*. EMNLP. (nếu nhắc đến SBERT đã thử)

## 10. Code liên quan

| Code | Vai trò | Trạng thái |
|---|---|---|
| `/home/clyde/Downloads/sasrec-paper(3).ipynb` | Train SASRec (split `tr+va`, 1-head) | Gốc sạch dùng để chốt checkpoint |
| `Kaggle/outputs/score_sasrec_clean.py` | Chấm lại SASRec test/ứng viên sạch | Dùng cho kết quả chốt |
| `Kaggle/outputs/fusion_clean.py` | Chấm ALS cùng matrix + fit reranker trên toàn bộ tập val (test vẫn chấm toàn bộ tập test) | Dùng cho kết quả chốt |
| `Kaggle/models/sasrec_worker_subproc.py` | Worker eval cũ (đã vá: default 1-head, mask gt-in-seq) | Cũ, đã vá để tránh lặp lỗi |
| `Kaggle/als-sasrec(4).ipynb` | Notebook eval/fusion cũ (cell 15 đã vá không dùng `te_flat`) | Cũ, chỉ tham chiếu |
| `/home/clyde/Downloads/notebookd8843132fb.ipynb` | Notebook hybrid/ablation mới hơn | Có lỗi history test (`va_flat` only) + `N_HEADS=2` |
| `Kaggle/samplemodel/sasrec_worker_subproc.py`, `train_inblock_ddp.py` | Code trong run samplemodel | Artifact run thử |

## 11. Kết quả chạy trước đó (cũ / không dùng làm kết luận)

| Lần chạy / file | Kết quả | Lý do không dùng |
|---|---|---|
| `Kaggle/clean_eval_v1/clean_audit_results.json` (SASRec cũ) | SASRec 0,6499 / 0,4291 | SASRec eval dùng `te_flat` làm history (leak target) |
| `Kaggle/clean_eval_v1/remaining_models_audit.json` (fusion cũ) | rank-fusion 0,6364; early_mlp 0,6406/0,6507 | Dựa trên SASRec score leak |
| `Kaggle/clean_eval_v1/clean_audit_results.json` (`rerank_mlp_clean_split`) | 0,8825 / 0,7414 | Train trên 80% đầu test, slice 485.605 không đại diện |
| `Kaggle/samplemodel/fusion_benchmark_no_sbert/benchmark_no_sbert.json` | early_mlp 0,7299 / 0,5651; lgbm 0,7687 / 0,5980 | SASRec input sai history (`va_flat` only, thiếu `tr`) |
| `Kaggle/models/early_fusion_exp/early_fusion_report.json` | 0,7791 / 0,6406 | Dựa trên SASRec score leak |
| `Kaggle/clean_eval_v1/final_verification_check.json` (quarantine) | ~0,97–1,0 | NaN evaluator / lỗi nạp checkpoint |

## 12. Nguồn số liệu và artifact (sạch)

- `Kaggle/outputs/fusion_clean_report.json` — kết quả model chốt (fit trên toàn bộ tập val).
- `Kaggle/outputs/extra_rerankers_clean.json` — LGBM/listwise trên input sạch.
- `Kaggle/outputs/sasrec_clean_check.json` — SASRec chấm lại khớp checkpoint.
- `Kaggle/outputs/clean_model_verification.json` — kiểm tra shape/NaN/gt-in-history.
- `Kaggle/outputs/ci95_clean_models.json` — CI95 bootstrap cho model sạch (ALS/SASRec/static/early_mlp + listwise/LGBM).
- `Kaggle/outputs/kaggle_v5_clean_rerank_report.json` — xác nhận Kaggle kernel v5 (ALS aligned đúng).
- `Kaggle/outputs/early_mlp_clean_state.pt` — trọng số model chốt.
- `Kaggle/outputs/score_sasrec_clean.py`, `Kaggle/outputs/fusion_clean.py` — script tái tạo.
- `Kaggle/clean_eval_v1/ci95_static_fusions_audit.json` — CI95 prefix 500k.
- `Kaggle/audit_als_sasrec/audit_report.json` — kiểm tra vệ sinh mảng điểm cũ.

## 13. Demo

- Model file (chốt): `model_demo/listwise_mlp_10ep.pt` (https://github.com/TnClync/DATN/blob/main/model_demo/listwise_mlp_10ep.pt)
- Config: `model_demo/model_config.json`

- Model demo: `listwise_mlp_10ep` (chốt, tốt nhất). Baseline: ALS, SASRec.
- Offline: `python scripts/demo_clean_rerank.py --n 10`.
- App/UI: tab **Clean Model** (`/demo.html` hoặc `http://localhost:8000`, login `demo/demo123`) gọi `/demo/clean?n=100&offset=0`; hiển thị top-10 gợi ý và tô sáng hit.
- Lưu ý đọc demo: mẫu nhỏ có thể dao động; kết luận dùng full test 2.428.022 user (listwise 0.7661/0.5830 > early_mlp 0.7641/0.5794 > SASRec 0.7070/0.4900 > ALS 0.6887/0.5351).
- Hạn chế demo: protocol 1+100 dùng candidate nội bộ nên không có ảnh/tên sản phẩm thật; Storefront cần `artifacts_combined` + metadata DB local.
