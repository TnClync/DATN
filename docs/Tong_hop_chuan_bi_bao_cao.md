# TỔNG HỢP CHUẨN BỊ VIẾT BÁO CÁO

> **Cập nhật:** 07/12/2026 · **Mục đích:** một chỗ duy nhất để tra khi viết/chốt báo cáo.
> **Không thay thế báo cáo.** Nội dung đầy đủ nằm ở `docs/Bao_cao_day_du.md` (nguồn sinh ra bản nộp).
> **Bản nộp:** `docs/Bao_cao_TDTU.docx` · **Tóm tắt:** `docs/Tom_gon_do_an.md` · **Q&A:** `docs/Kich_ban_bao_ve.md`.

---

## 0. Thông tin hành chính (lấy từ `docs/Đồ án progress.xlsx`)

- **Đề tài:** Xây dựng mô hình khuyến nghị lai dựa trên học sâu cho thương mại điện tử.
- **Mã đề tài:** ĐATN31 · **GVHD:** Hồ Thị Linh.
- **Sinh viên:** Nguyễn Minh Tuấn (523H0191) · Nguyễn Gia Nhật Khánh (523H01).
- **Thời gian:** 12 tuần, 08/08/2026 → 25/12/2026.
- **Mốc còn lại:** Tuần 10 (05–11/12) → **Tuần 11 nộp báo cáo (12–18/12)** → **Tuần 12 bảo vệ (19–25/12)**. Hôm nay 07/12 = đang ở Tuần 10.

---

## 1. Trạng thái một dòng

Dữ liệu + model + eval **xong**; báo cáo đầy đủ **đã có nhưng chưa finalize** (Tuần 8 = 70%, Tuần 9 = 0% trong file tiến độ); **chưa có slide**; eval full-catalog/2.4M user **đã fail** (`DeadKernelError`) và đang được ghi là giới hạn, không phải kết quả.

---

## 2. Bản đồ nguồn — viết cái gì thì lấy từ đâu

| Việc | File nguồn | Ghi chú |
|---|---|---|
| Nội dung báo cáo chính (12 chương + A–H) | `docs/Bao_cao_day_du.md` | Sửa ở đây rồi sinh lại `.docx` |
| Bản nộp theo template TDTU | `docs/Bao_cao_TDTU.docx` | Sinh từ file trên bằng script |
| Tóm tắt 1 trang / executive | `docs/Tom_gon_do_an.md` | Số liệu đã chốt |
| Cơ sở lý thuyết | `docs/Co_so_nen.md` | Bài báo nền, định nghĩa |
| Lập luận cải thiện mô hình | `docs/Ke_hoach_cai_thien_mo_hinh_va_co_so_lap_luan.md` | Dùng cho Ch.3–5 |
| Kiến trúc RGH / fusion | `docs/RGH_Architecture.md`, `docs/Deep_Hybrid_Recommender_Design.md`, `docs/Hai_model_fusion_v2.md` | Dùng cho Ch.6 |
| Số liệu gốc | `docs/results/*.json`, `artifacts/results/*.json`, `.scratch/eval-per-user-datn_out/per_user_stats.json` | **Nguồn chuẩn** — xem §4 |
| Kịch bản + Q&A | `docs/Kich_ban_bao_ve.md` | Dùng cho Phụ lục H và slide |
| Hình | `docs/figures/fig_6_1 … fig_7_1` + bản `*_nckh` | 6 hình chính |
| Hướng dẫn demo | `docs/Huong_dan_cai_dat_va_demo.md` | Dùng cho Ch.10 / phụ lục D |
| Sườn cũ | `docs/Suong_bao_cao.md` | **Không lấy số từ đây** (đã lệch) |

> Quy tắc: **một số liệu chỉ có một nguồn**. Bảng ở §4 dưới đây là bản chốt; nếu báo cáo khác bảng này thì sửa báo cáo.

---

## 3. Khung báo cáo và việc cần làm từng chương

| Chương | Nội dung chốt | Trạng thái | Việc cần làm trước khi nộp |
|---|---|---|---|
| 1. Tổng quan | Bối cảnh, mục tiêu, đóng góp, RQ1–RQ3 | Có | Rà lại con số trong phần “Kết quả nòng cốt” |
| 2. Cơ sở lý thuyết | ALS/BPR/LightGCN/SBERT/BLaIR/W&D/DCN-V2/two-stage/Burke/sampled metrics | Có | Đủ trích dẫn; giữ Phụ lục F khớp |
| 3. Dataset & audit | 2.464.371 item / 2.559.404 user; train 45.609.800 dòng; audit leak-free; coverage | Có | Rà lại 6,13% out-of-catalog và coverage 62,29% user |
| 4. Baseline | Bảng ALS/BPR/SBERT/ALS+BPR/Late Fusion | Có | Không trộn protocol holdout vào bảng 1+99 |
| 5. Content branch | Metadata cũ vs rebuild v4; SBERT 0,4362→0,6096; BLaIR bị loại | Có | Giữ đúng “content sống lại nhờ dữ liệu” |
| 6. Kiến trúc | RGH v4, Late Fusion V3, Early Fusion V3, LambdaRank, Stacked; 5 tiêu chí chọn | Có | 4 hình 6.1–6.4 + 6.5 phải hiển thị đúng |
| 7. Protocol | 1+99, leak-free, tune val, test 1 lần, bootstrap + Wilcoxon + McNemar | Có | Hình 7.1 + giải thích Recall≡HR |
| 8. Kết quả | Bảng 5k/20k, CI95, paired test, Recall@K | Có | §8.1 đã đổi thành “Bảng tổng hợp kết quả”; tách rõ 1+99 vs holdout N=7500 vs report N=2000 |
| 9. Ablation & lỗi | H1–H6, thắng/thua theo user, cold-ish | Có | Ghi rõ H2/H3 là bằng chứng **gián tiếp** |
| 10. Triển khai | FastAPI, two-stage inference, ràng buộc 8GB, tái lập | Có | Khớp `src/api`, `src/serving`, demo |
| 11. Datasets | Nguồn Amazon, catalogue, rebuild metadata v4, split | Có | Khớp số ở Ch.3 |
| 12. Kết luận | 4 kết luận chốt + RQ + hướng phát triển + giới hạn | Có | Không thêm claim mới ngoài §5 |
| Phụ lục A–H | Metrics đầy đủ, hyperparams, kernel, tái lập, sự cố, TLTK, glossary, Q&A | Có | Rà A.1 khớp bảng §4 |

---

## 4. Số liệu chuẩn (nguồn chân lý)

### 4.1 Protocol 1+99, N = 5.000 (`test_5000`)

| Model | Recall@5 | Recall@10 | Recall@20 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| ALS | 0.5740 | 0.6752 | 0.7770 | 0.4925 | 0.4476 |
| BPR | 0.5326 | 0.6340 | 0.7314 | 0.4386 | 0.3899 |
| SBERT (content-only) | 0.4728 | 0.6096 | 0.7348 | 0.3928 | 0.3411 |
| ALS+BPR (50/50) | 0.6532 | 0.7370 | 0.8092 | 0.5499 | 0.4996 |
| Late Fusion V3 | 0.6940 | 0.7736 | 0.8404 | 0.5846 | 0.5327 |
| **Early Fusion V3** | **0.8238** | **0.9004** | **0.9580** | **0.7305** | **0.6819** |

### 4.2 Mở rộng 20.000 user (`test_extended`) — kết luận không đổi

| Model | HR@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| ALS | 0.6747 | 0.4938 | 0.4496 |
| BPR | 0.6454 | 0.4454 | 0.3950 |
| SBERT | 0.6076 | 0.3951 | 0.3447 |
| ALS+BPR | 0.7394 | 0.5527 | 0.5026 |
| Late Fusion V3 | 0.7780 | 0.5886 | 0.5365 |
| **Early Fusion V3** | **0.8998** | **0.7345** | **0.6872** |

EF V3 CI95 (20k): **[0.8957; 0.9038]** — thứ hạng 6 model không đổi.

### 4.3 CI95 + paired test (5.000 user)

| Model | Recall@10 | CI95 | NDCG@10 | CI95 |
|---|---:|---|---:|---|
| ALS | 0.6752 | [0.6624; 0.6878] | 0.4925 | [0.4815; 0.5040] |
| ALS+BPR | 0.7370 | [0.7250; 0.7484] | 0.5499 | [0.5393; 0.5612] |
| Late Fusion V3 | 0.7736 | [0.7618; 0.7850] | 0.5846 | [0.5739; 0.5952] |
| **Early Fusion V3** | **0.9004** | **[0.8922; 0.9084]** | **0.7305** | **[0.7212; 0.7397]** |

| So sánh | ΔNDCG@10 | Wilcoxon p | McNemar (A đúng/B sai : B đúng/A sai) | McNemar p |
|---|---:|---|---|---:|
| EF vs ALS | +0.2380 | < 1e-300 | **1.194 : 68** | 1,3e-266 |
| EF vs ALS+BPR | +0.1806 | 1,7e-282 | 872 : 55 | 4,5e-190 |
| EF vs Late Fusion | +0.1459 | 2,4e-236 | 681 : 47 | 4,3e-145 |
| Late Fusion vs ALS | +0.0922 | 8,6e-145 | 726 : 234 | 3,2e-59 |

EF thắng ALS trên **2.906 user**, thua **377**, hoà **1.717**.

### 4.4 Protocol holdout RGH, N = 7.500 (bảng riêng — **không** so Δ chéo với 4.1)

| Model | HR@5 | HR@10 | HR@20 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| ALS (toàn bộ user, coverage 62,29%) | 0.4004 | 0.4787 | 0.5665 | 0.3520 | 0.3274 |
| ALS (chỉ user có factor CF) | — | 0.7064 | — | 0.5338 | 0.4901 |
| BPR | 0.3856 | 0.4667 | 0.5567 | 0.3194 | 0.2888 |
| LightGCN | 0.6580 | 0.7415 | 0.8145 | 0.5707 | 0.5260 |
| SBERT | 0.4697 | 0.6019 | 0.7328 | 0.3928 | 0.3440 |
| **RGH v4 (Proposed)** | **0.7227** | **0.7983** | **0.8681** | **0.6374** | **0.5945** |
| LambdaRank Two-Stage | 0.7244 | 0.8028 | 0.8689 | 0.6399 | 0.5961 |
| Stacked Ensemble | 0.7232 | 0.8016 | 0.8675 | 0.6372 | 0.5929 |
| RGH v2 (bug mapping) | 0.6583 | 0.7427 | 0.8153 | 0.5705 | 0.5253 |

Trọng số RGH học được sau 20 epoch: **a_cf 0,60 → 0,735 · a_gcn 0,30 → 0,499 · a_txt 0,10 → 0,299**.

### 4.5 Mức tăng tương đối (dùng khi bị hỏi “tăng bao nhiêu?”)

| So sánh | Recall@10 | Tương đối |
|---|---:|---:|
| EF vs ALS | +0.2252 | **+33,3%** |
| EF vs ALS+BPR | +0.1634 | **+22,2%** |
| EF vs Late Fusion | +0.1268 | **+16,4%** |
| Late Fusion vs ALS | +0.0984 | +14,6% |
| SBERT mới vs cũ (0,4362) | +0.1734 | **+39,8%** |
| NDCG@10 EF vs ALS | +0.2380 | +48,3% |
| RGH v4 vs LightGCN (HR@10) | +0.0568 | +7,7% |

### 4.6 Ablation H1–H6 (chốt)

| Giả thuyết | Bằng chứng | Loại |
|---|---|---|
| H1 — neo-CF đúng | RGH v2 bug index 0,7427 ≈ LightGCN 0,7415; sửa mapping → 0,7983 | Trực tiếp |
| H2 — chuẩn hoá per-user | V2 0,8826 → V3 0,9004 | **Gián tiếp** |
| H3 — listwise vs BCE | +1,78 điểm (V2→V3, đồng thời đổi SBERT) | **Gián tiếp** |
| H4 — content đóng góp | a_txt 0,10→0,299; SBERT-only 0,6096 | Trực tiếp |
| H5 — graph đóng góp | RGH 0,7983 vs LightGCN 0,7415 (+5,68); a_gcn 0,30→0,499 | Trực tiếp |
| H6 — so ensemble | RGH > ALS+BPR; Stacked/LambdaRank ≈ RGH ⇒ fusion feature là chính | Trực tiếp |

### 4.7 Số liệu dữ liệu (Ch.3/Ch.11)

- Catalogue đánh giá: **2.464.371 item / 2.559.404 user**.
- Train **45.609.800** dòng · Validation **4.998.646** · Test **8.281.078** (1 positive/user).
- Metadata rebuild v4: **3.686.940 item**; product_text 99,97% · title 99,95% · brand 97,09% · category 89,5% · description 82,08%; 1.176 item thiếu toàn bộ metadata.
- SBERT v2: 768-d, 2.464.371 × 768, metadata-only (leak-free).
- Coverage: CF 62,29% user / 93,87% item; content 99,97% item; **~6,13% test positive out-of-catalog**.
- Early Fusion V3: vector 1.671-d → DCN cross 3 lớp + MLP 512→256→128→1 → listwise (1 pos + 40 neg). Late Fusion V3: z-score per-user, trọng số 0,35/0,35/0,30.

---

## 5. Được nói / không được nói

**Được nói:**
- EF V3 vượt ALS +33,3% tương đối, CI95 không chồng lấn, McNemar 1.194:68, lặp lại trên 20k user.
- RGH v4 vượt LightGCN +5,68 điểm (cùng phủ 100% user); content được “mở” gấp 3 lần.
- Metadata rebuild là nút thắt: SBERT 0,4362 → 0,6096 (+39,8%).

**Không được nói:**
- “RGH vượt ALS +66,8%” — dòng ALS 0,4787 là ALS trên toàn user, 37,71% user không có factor CF.
- “Vượt mọi baseline / SOTA” — LambdaRank 0,8028 và Stacked 0,8016 vẫn nhỉnh hơn RGH ~0,4 điểm.
- So Δ chéo giữa 1+99 (N=5.000), holdout (N=7.500) và report (N=2.000).
- “Đã full-catalog” — chưa; chỉ sampled 1+99.
- “Temporal-strict / dự đoán tương lai” — split theo user, test chồng lấn train.

---

## 6. Hình và bảng phải có

**Hình** (`docs/figures/`, có bản `.png`):

| Hình | File | Chèn ở |
|---|---|---|
| 6.1 Pipeline dữ liệu | `fig_6_1_pipeline.png` | §6.0 |
| 6.2 Kiến trúc RGH v4 | `fig_6_2_rgh.png` (bản NCKH: `fig_6_2_rgh_nckh.png`) | §6.1 |
| 6.3 Late Fusion V3 | `fig_6_3_late_fusion.png` | §6.2 |
| 6.4 Early Fusion V3 | `fig_6_4_early_fusion.png` (bản NCKH: `fig_6_4_early_fusion_nckh.png`) | §6.3 |
| 6.5 Bản đồ chọn mô hình | `fig_6_5_chon_mo_hinh.png` | §6.7.3 |
| 7.1 Protocol đánh giá | `fig_7_1_protocol.png` | §7.1 |

**Bảng bắt buộc:** 8.1 (tổng hợp — bỏ chữ “mẫu”), 8.2.2 (Recall@K tách 2 protocol), 8.6a (CI95 5k), 8.6b (20k), 8.6c (paired test), 9.1 (H1–H6), A.1 (metrics đầy đủ).

---

## 7. Checklist trước khi nộp

- [x] Sửa tiêu đề **§8.1** (đã đổi thành “Bảng tổng hợp kết quả”); rà lại bảng tổng hợp: tách rõ 1+99 / holdout N=7500 / report N=2000.
- [ ] Rà mọi con số trong `Bao_cao_day_du.md` khớp bảng §4; đặc biệt Δ, %, CI.
- [ ] Giữ đúng các câu “giới hạn trung thực” ở Ch.3, Ch.9, Ch.12 (đừng xoá để báo cáo “đẹp”).
- [ ] Sinh lại `Bao_cao_TDTU.docx`; mở Word → cập nhật field Mục lục (**F9**) → kiểm tra hình/bảng không vỡ.
- [ ] Kiểm tra bìa, thông tin SV/GVHD, đánh số trang, tài liệu tham khảo, chữ ký xác nhận (nếu khoa yêu cầu).
- [ ] Xuất thêm PDF nếu khoa yêu cầu.
- [ ] Cập nhật `docs/Đồ án progress.xlsx`: Tuần 8/9/10 cho khớp thực tế (hiện 70% / 0% / trống).
- [ ] Làm slide bảo vệ (8 slide theo `Kich_ban_bao_ve.md` §1) + tập demo.
- [ ] Nộp trước **18/12**; để dư 1–2 ngày cho phản hồi GVHD.

**Thứ tự ưu tiên:** (1) chốt nội dung + bảng §8.1 → (2) sinh docx/PDF → (3) xin GVHD duyệt → (4) slide → (5) demo.

---

## 8. Lệnh tái tạo

```bash
cd /home/clyde/DATN

# Sinh bản nộp TDTU từ báo cáo đầy đủ (template khoa)
.venv/bin/python scripts/md_to_docx_template.py docs/Bao_cao_day_du.md docs/Bao_cao_TDTU.docx

# Sinh bản đầy đủ + kịch bản bảo vệ
.venv/bin/python scripts/md_to_docx.py docs/Bao_cao_day_du.md docs/Bao_cao_day_du.docx
.venv/bin/python scripts/md_to_docx.py docs/Kich_ban_bao_ve.md docs/Kich_ban_bao_ve.docx

# Kiểm tra nhanh số liệu đã lưu (không cần chạy lại kernel)
python -c "import json;d=json.load(open('.scratch/eval-per-user-datn_out/per_user_stats.json'));print(d['splits']['test_5000']['metrics']['early_fusion_v3'])"

# Cập nhật knowledge graph sau khi sửa tài liệu/code
graphify update .

# Demo
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

> `scripts/md_to_docx_template.py` đọc template `docs/TemplateBaoCaoMonHoc_KhoaCNTT.dotx.docx` và tự tạo bản `.docx` tạm ở `/tmp/opencode/template.docx`.

---

## 9. Câu hỏi cần chốt với GVHD (trước khi finalize)

1. Báo cáo nộp **tiếng Việt** (`Bao_cao_TDTU.docx`) hay cần thêm bản **tiếng Anh** (`Bao_cao_day_du_en.md`)?
2. Có bắt buộc **full-catalog / 1+999 negative** không? (Hiện chỉ có sampled 1+99; full-test 2.4M đã fail.)
3. Giới hạn **số trang** báo cáo và **số slide / thời lượng** bảo vệ?
4. Có cần **demo trực tiếp** trên máy hội đồng hay chỉ video/screenshot?
5. Mẫu bìa + xác nhận của khoa/GVHD có cần bản cứng không?

---

## 10. Việc còn thiếu (ngoài báo cáo)

- **Slide bảo vệ:** chưa có `.pptx`. Dựng 8 slide từ `docs/Kich_ban_bao_ve.md` §1 + hình §6.
- **Progress.xlsx:** Tuần 8–10 đang lệch thực tế.
- **Full-catalog eval (tuỳ chọn):** kernel `kaggle/account14_eval_full_test` chết (`DeadKernelError`); `artifacts/eval_full_test/` trống. Chỉ làm nếu GV yêu cầu.
- **Dọn repo (không bắt buộc):** `.scratch/`, `2023/`, `app/frontend/tsconfig.tsbuildinfo`, `dataset-metadata.json` đang untracked.
