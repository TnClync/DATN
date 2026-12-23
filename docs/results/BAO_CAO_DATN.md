# XÂY DỰNG MÔ HÌNH LAI GHÉP CHO HỆ THỐNG KHUYẾN NGHỊ SẢN PHẨM

**BÁO CÁO ĐỒ ÁN TỐT NGHIỆP**

- Trường Đại học Tôn Đức Thắng — Khoa Công nghệ Thông tin
- Tác giả: Nguyễn Minh Tuấn (523H0191), Nguyễn Gia Nhật Khánh (523H0149)
- Giảng viên hướng dẫn: TS. Hồ Thị Linh
- Thành phố Hồ Chí Minh, năm 2026

> Bản `.md` này được lập lại từ báo cáo `.docx` của nhóm và đối chiếu với số liệu sạch trong repository: `Kaggle/outputs/fusion_clean_report.json`, `Kaggle/outputs/ci95_clean_models.json`, `Kaggle/outputs/hybrid_bpr_clean_200kval_report.json`, `Kaggle/outputs/early_mlp_bpr_clean_200kval_report.json`, `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json`, `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`, `Kaggle/bpr/bpr_clean_local_test.json`, `model_demo/model_config.json`, `New Data/5core_prepped/5core_prepped/split_metadata.json`, `docs/results/data_pipeline.md`, `docs/results/bao_cao_tong_hop_danh_gia.md`, `docs/results/bao_cao_sbert.md` và mã nguồn demo (`app/src/api/main.py`, `app/src/serving/listwise_service.py`, `app/frontend/src/App.tsx`). Các con số được giữ theo bản đã kiểm soát rò rỉ dữ liệu.

---

## TÓM TẮT

Đề tài xây dựng và đánh giá một mô hình lai cho bài toán gợi ý sản phẩm thương mại điện tử trên dữ liệu đánh giá Amazon thuộc hai lĩnh vực Books và Electronics. Sau khi lọc 5-core hai chiều và chia dữ liệu theo thứ tự thời gian của từng người dùng (leave-last-out), danh mục gộp còn 930.677 sản phẩm và tập test có 2.428.022 người dùng được đánh giá.

Mô hình đề xuất triển khai trong demo kết hợp hai mô hình cơ sở thuộc hai họ khác nhau — ALS (lọc cộng tác) và SASRec (gợi ý theo chuỗi) — bằng một mạng MLP nhỏ (705 tham số) huấn luyện với hàm mất mát listwise trên chín đặc trưng rút từ điểm và thứ hạng của hai mô hình trên cùng một tập ứng viên. Theo giao thức lấy mẫu 1+100, mô hình triển khai Listwise MLP 10ep đạt HR@10 = 0,7661 và NDCG@10 = 0,5830, so với 0,7070/0,4900 của SASRec, 0,6887/0,5351 của ALS và 0,7222/0,5522 của cách trộn tĩnh z-score tốt nhất. Ngoài ra, thí nghiệm mở rộng đưa thêm nhánh BPR-MF (12 đặc trưng, 897 tham số, fit trên 200.000 user validation) đạt HR@10 = 0,7829 và NDCG@10 = 0,5987 trên toàn bộ tập test, vượt có ý nghĩa mô hình hai nhánh (+0,01610 NDCG@10 trên kiểm định bắt cặp 200.000 user), hiện được ghi nhận riêng vì chưa chạy bản full-val và chưa tích hợp vào demo. Mô hình được huấn luyện tầng kết hợp trên tập validation, chấm tập test đúng một lần; khoảng tin cậy 95% theo bootstrap 2.000 lần được tính và quy trình hai nhánh được chạy lại độc lập trên Kaggle để đối chiếu.

Nhánh nội dung SBERT ở phiên bản đầu tiên bị lỗi ánh xạ (chỉ có Books) nên gần mức ngẫu nhiên (`NDCG@10 ≈ 0,0503`). Sau khi sửa lại ánh xạ đúng `item_idx` cho cả Books và Electronics (`930.488 / 930.677`, đạt coverage **99,98%**), SBERT đơn lẻ đạt HR@10 = **0,4987** và NDCG@10 = **0,3022**; khi đưa vào 4 kiểu fusion trên cùng tập test sạch (`500k val` → full test `2.428.022` user), SBERT cải thiện mạnh ở mọi biến thể: `Listwise MLP + SBERT` đạt HR@10 = **0,8009** / NDCG@10 = **0,6122** và `In-Block Gated Residual + SBERT` đạt HR@10 = **0,8011** / NDCG@10 = **0,6122** (paired Δ = **+0,02956 NDCG@10**, CI95 `[+0,02930; +0,02983]`). Quy trình đánh giá được kiểm soát rò rỉ: lịch sử đầu vào không chứa đáp án, tầng kết hợp chỉ học trên validation và tập test chỉ chấm một lần. Ứng dụng demo gồm hai tab, hiện phục vụ suy luận trực tuyến của mô hình hai nhánh `listwise_mlp_10ep`.

**Từ khóa:** hệ thống gợi ý, mô hình lai, ALS, SASRec, xếp hạng listwise, đánh giá có kiểm soát rò rỉ.

## ABSTRACT

This thesis develops and evaluates a hybrid model for e-commerce product recommendation on Amazon Books and Electronics reviews. After two-sided 5-core filtering and a per-user leave-last-out split, the combined catalog contains 930,677 items and the test set has 2,428,022 evaluated users.

The proposed model deployed in the demo combines ALS (collaborative filtering) and SASRec (sequential recommendation) through a 705-parameter MLP trained with a listwise loss on nine features derived from the scores and ranks of both models over the same candidate set. Under the sampled 1+100 protocol, the deployed Listwise MLP 10ep model reaches HR@10 = 0.7661 and NDCG@10 = 0.5830, against 0.7070/0.4900 for SASRec, 0.6887/0.5351 for ALS and 0.7222/0.5522 for the best static z-score blend. In addition, a three-branch extension adding BPR-MF (12 features, 897 parameters, fitted on 200,000 validation users) achieves HR@10 = 0.7829 and NDCG@10 = 0.5987 on the full test set, significantly outperforming the two-branch model (+0.01610 NDCG@10 on a paired 200,000-user bootstrap test); it is reported separately because the full-val run and demo integration are pending. The combination layer is fitted on validation only and scored on test once; 95% bootstrap intervals over 2,000 resamples are reported and the two-branch clean pipeline was re-run independently on Kaggle.

The initial Sentence-BERT content branch suffered from catalog misalignment (Books only, NDCG@10 ≈ 0.0503). After rebuilding aligned 384-dim embeddings for both Books and Electronics (930,488 / 930,677 items, 99.98% coverage), standalone SBERT reaches HR@10 = 0.4987 and NDCG@10 = 0.3022, and consistently improves all four fusion strategies on the clean 1+100 test set (500k val fit → full 2,428,022 test): Listwise MLP + SBERT achieves HR@10 = 0.8009 / NDCG@10 = 0.6122 and In-Block Gated Residual + SBERT achieves HR@10 = 0.8011 / NDCG@10 = 0.6122 (paired Δ = +0.02956 NDCG@10, 95% CI [+0.02930, +0.02983]). The evaluation pipeline controls leakage: input history excludes the target item, the combination layer is fit on validation only, and the test set is scored once. The demo web app has two tabs; the recommendation tab currently serves the two-branch `listwise_mlp_10ep` model online from a user-supplied history.

**Keywords:** recommender systems, hybrid model, ALS, SASRec, listwise ranking, leakage-controlled evaluation.

---

## MỤC LỤC

- Tóm tắt / Abstract
- Danh mục từ viết tắt
- Chương 1. Tổng quan
- Chương 2. Cơ sở lý thuyết
- Chương 4. Xây dựng mô hình đề xuất
- Chương 5. Thực nghiệm, đánh giá và demo
- Chương 6. Kết luận và hướng phát triển
- Tài liệu tham khảo
- Phụ lục

## DANH MỤC TỪ VIẾT TẮT

| Viết tắt | Ý nghĩa |
|---|---|
| ALS | Alternating Least Squares |
| CE | Cross-Entropy |
| GELU | Gaussian Error Linear Unit |
| HR | Hit Rate |
| LGBM | Light Gradient Boosting Machine |
| MLP | Multilayer Perceptron |
| MRR | Mean Reciprocal Rank |
| NDCG | Normalized Discounted Cumulative Gain |
| RRF | Reciprocal Rank Fusion |
| SASRec | Self-Attentive Sequential Recommendation |
| SBERT | Sentence-BERT |

---

# CHƯƠNG 1. TỔNG QUAN

## 1.1 Lý do chọn đề tài

Trên một sàn thương mại điện tử, số sản phẩm lớn hơn nhiều so với những gì người dùng có thể xem hết. Trong bộ dữ liệu của nhóm, sau lọc 5-core hai chiều còn 930.677 sản phẩm thuộc Books và Electronics, với khoảng 2,4 triệu người dùng có đủ lịch sử để đánh giá. Hệ thống gợi ý có nhiệm vụ rút ra danh sách ngắn các sản phẩm người dùng nhiều khả năng quan tâm tiếp theo, và chất lượng danh sách này ảnh hưởng trực tiếp đến khả năng tìm được sản phẩm mong muốn.

Hai nguồn tín hiệu phổ biến là cấu trúc chung của ma trận tương tác, khai thác bởi lọc cộng tác, và thứ tự thời gian của các lần tương tác, khai thác bởi gợi ý theo chuỗi. Hai nguồn này không thay thế nhau. Trong thực nghiệm của nhóm, ALS đạt NDCG@10 = 0,5351 cao hơn 0,4900 của SASRec, nhưng SASRec lại có HR@10 = 0,7070 cao hơn 0,6887 của ALS. Hai mô hình đưa đáp án vào top-10 ở những mức độ và vị trí khác nhau, nên có cơ sở để kết hợp.

Từ đó nảy sinh ba câu hỏi thực tế: nên kết hợp điểm bằng công thức cố định hay để một mô hình nhỏ học cách kết hợp; thông tin nội dung sản phẩm có bổ sung thêm được gì không; và làm sao biết con số đo được phản ánh đúng chất lượng mô hình. Câu hỏi thứ ba không mang tính lý thuyết: nhóm từng gặp kết quả quá cao ở giai đoạn đầu và phải truy nguyên nguyên nhân, nên độ tin cậy của quy trình đánh giá trở thành một phần của đề tài.

## 1.2 Mục tiêu thực hiện đề tài

Mục tiêu tổng quát là nghiên cứu và xây dựng mô hình lai ghép cho gợi ý sản phẩm thương mại điện tử nhằm nâng cao độ chính xác so với từng mô hình riêng. Cụ thể:

1. Thu thập, tiền xử lý và chia dữ liệu Amazon (Books, Electronics) theo cách không làm lộ thông tin test.
2. Huấn luyện hai mô hình cơ sở thuộc hai họ khác nhau: ALS cho lọc cộng tác, SASRec cho gợi ý theo chuỗi.
3. Đề xuất tầng kết hợp học được từ điểm của hai mô hình cơ sở; đồng thời thử nghiệm nhánh nội dung SBERT.
4. Đánh giá bằng HR@K, NDCG@K, MRR có khoảng tin cậy và so sánh với các cách trộn không học.
5. Xây dựng demo cho phép so sánh thứ hạng của ba mô hình trên cùng một người dùng và gợi ý từ lịch sử nhập trực tiếp.

## 1.3 Phạm vi và giả định

- Dữ liệu: đánh giá sản phẩm Amazon của hai lĩnh vực Books và Electronics, lọc 5-core hai chiều hai lượt (mục 4.1.1), `item_key = domain::asin`.
- Bài toán: phản hồi ngầm. Mọi tương tác đều là tín hiệu dương, không lọc theo `rating`. Dự đoán sản phẩm tiếp theo của người dùng đã có lịch sử; người dùng mới hoàn toàn (cold-start user) nằm ngoài phạm vi huấn luyện và được xử lý bằng most-popular ở demo.
- Đánh giá chính: giao thức lấy mẫu 1+100 trên 2.428.022 người dùng test. Xếp hạng toàn catalog 930.677 sản phẩm chưa chạy cho mô hình chốt và được ghi nhận là hạn chế.
- Demo: suy luận trực tuyến là xấp xỉ phục vụ (mục 5.5.3), không thay thế số liệu offline; hệ thống chưa đo hiệu quả kinh doanh thực tế.

## 1.4 Câu hỏi nghiên cứu và đóng góp

Ba câu hỏi nghiên cứu:

- **RQ1:** Bộ kết hợp học được từ điểm của ALS và SASRec có cải thiện đáng kể so với từng mô hình riêng và so với công thức kết hợp cố định không?
- **RQ2:** Nhánh nội dung SBERT có đóng góp thêm khi đưa vào mô hình kết hợp không?
- **RQ3:** Khi nào một kết quả xếp hạng cao phải bị coi là đáng ngờ, và quy trình nào bảo đảm số liệu đáng tin?

Đóng góp của đề tài:

1. Quy trình chấm điểm sạch cho các mô hình trên cùng một ma trận ứng viên: tầng kết hợp chỉ học trên validation, test chấm một lần, lịch sử test không chứa đáp án.
2. Mô hình lai listwise MLP 2 nhánh (9 đặc trưng, 705 tham số) đạt HR@10 = 0,7661 và NDCG@10 = 0,5830 trên 2.428.022 người dùng, vượt có ý nghĩa ALS, SASRec, trộn tĩnh và MLP gọn 6 đặc trưng. Khi bổ sung nhánh thứ ba, kết quả offline tốt hơn: `+BPR` đạt 0,7829 / 0,5987, `+SBERT` đạt 0,8009 / 0,6122 (`In-Block Gated +SBERT` đạt 0,8011 / 0,6122). Bản đóng gói demo hiện tại vẫn là 2 nhánh (`model_demo/listwise_mlp_10ep.pt`).
3. Ứng dụng demo hai tab, trong đó tab Gợi ý đã gọi suy luận trực tuyến của Listwise MLP 10ep từ lịch sử do người dùng nhập, kèm fallback most-popular cho người dùng ít lịch sử.

## 1.5 Quy trình đánh giá

Quy trình được thiết kế để so sánh công bằng và ngăn rò rỉ dữ liệu. ALS, SASRec và các nhánh mở rộng được chấm trên cùng ma trận ứng viên 1+100 (seed 2027), cùng tập 2.428.022 người dùng. Lịch sử đầu vào tách theo mốc thời gian: tập validation chỉ dùng lịch sử `train`; tập test dùng `train + validation`; sản phẩm đích không bao giờ nằm trong lịch sử. Tầng kết hợp chỉ học tham số trên tập validation, sau đó được đóng băng và chấm trên tập test đúng một lần. Mọi cấu hình train/chấm được đối chiếu cùng thiết lập trước khi ghi nhận kết quả; độ ổn định được ước lượng bằng bootstrap 2.000 lần theo user (CI95).

## 1.6 Bố cục báo cáo

Chương 2 trình bày cơ sở lý thuyết: lọc cộng tác, gợi ý theo chuỗi, lọc theo nội dung, mô hình lai, giao thức và độ đo. Chương 3 mô tả dữ liệu Amazon và quy trình xử lý (lọc 5-core, split leave-one-out, pipeline nội dung SBERT). Chương 4 trình bày mô hình đề xuất: đặc trưng, kiến trúc, hàm mất mát, thuật toán huấn luyện và suy luận. Chương 5 trình bày thiết lập thực nghiệm, kết quả, phân tích, thảo luận và demo. Chương 6 nêu kết luận, hạn chế và hướng phát triển.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

## 2.1 Bài toán gợi ý với phản hồi ngầm

Gọi $U$ là tập người dùng và $I$ là tập sản phẩm. Với mỗi người dùng $u$, chuỗi tương tác đã sắp theo thời gian là $S_u = (i_1, i_2, \dots, i_n)$. Với phản hồi ngầm, một tương tác (mua, đánh giá) chỉ cho biết người dùng quan tâm; không có tương tác không có nghĩa là không thích, mà có thể là chưa biết đến. Mô hình học hàm điểm $s(u, i)$, xếp các ứng viên theo điểm giảm dần, rồi đánh giá vị trí của đáp án thật trong danh sách.

## 2.2 Lọc cộng tác

Lọc cộng tác suy ra sở thích từ hành vi của người dùng tương tự, không cần nội dung sản phẩm. Phân rã ma trận biểu diễn mỗi người dùng và mỗi sản phẩm bằng vector ẩn, điểm là tích vô hướng [14].

ALS cho phản hồi ngầm [10] coi mỗi cặp $(u, i)$ là một quan sát với nhãn $p_{ui} = 1$ nếu có tương tác, gán độ tin cậy $c_{ui} = 1 + \alpha r_{ui}$ cao hơn cho cặp có tương tác:

$$
\min_{x,y} \sum_{u,i} c_{ui}\left(p_{ui} - x_u^{\mathsf T} y_i\right)^2 + \lambda\left(\sum_u \|x_u\|^2 + \sum_i \|y_i\|^2\right) \tag{2.1}
$$

Khi cố định một phía, bài toán còn lại là hồi quy bình phương tối thiểu có nghiệm đóng; ALS luân phiên giải hai phía đến hội tụ, không cần lấy mẫu âm. Đề tài chọn ALS làm đại diện nhánh lọc cộng tác vì chạy ổn định trên 28,6 triệu tương tác train và cho điểm dạng tích vô hướng dễ ghép.

## 2.3 Gợi ý theo chuỗi và SASRec

GRU4Rec [9] dùng GRU cho phiên duyệt web, Caser [20] dùng tích chập trên cửa sổ tương tác gần nhất. SASRec [12] thay hai cách đó bằng self-attention một chiều theo kiến trúc Transformer [21], mỗi vị trí chỉ nhìn các vị trí trước nó. Chuỗi tối đa $L$ item được cộng embedding vị trí; tại mỗi khối:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt d} + M\right)V \tag{2.2}
$$

Với $M$ là mặt nạ nhân quả, tiếp theo là feed-forward theo vị trí, kết nối tắt, layer-norm và dropout. Điểm ứng viên là tích vô hướng giữa trạng thái ẩn ở vị trí cuối và embedding item. BERT4Rec [19] mở rộng theo hướng hai chiều với mục tiêu che từ, nhưng không cần thiết cho nhánh thứ hai trong đề tài.

## 2.4 Lọc theo nội dung và SBERT

Lọc theo nội dung gợi ý item giống với item đã quan tâm, thường biểu diễn bằng TF-IDF của văn bản mô tả. Sentence-BERT [18] cho vector câu so sánh được bằng cosine; hồ sơ người dùng là trung bình vector các item trong lịch sử:

$$
s_C(u, i) = \cos\!\left(\frac{1}{|S_u|}\sum_{j \in S_u} v_j,\; v_i\right) \tag{2.3}
$$

Ưu điểm là chấm được item ít tương tác; nhược điểm là phụ thuộc chất lượng mô tả — trên Amazon nhiều trường mô tả trống hoặc rất ngắn. Đây là lý do nhánh SBERT được thử trong đề tài (mục 4.8), nhưng không phải bằng chứng rằng thông tin nội dung nói chung vô dụng.

## 2.5 Mô hình lai và kết hợp điểm số

Mô hình lai (hybrid recommender) kết hợp nhiều nguồn tín hiệu để bù điểm yếu của từng mô hình đơn lẻ. Burke [2] phân loại bảy chiến lược lai: *weighted, switching, mixed, feature combination, feature augmentation, cascade, meta-level*. Hướng dùng trong đề tài thuộc nhóm **weighted hybrid có trọng số học được**, tổ chức theo hai giai đoạn: (i) các mô hình thành phần sinh điểm cho cùng tập ứng viên; (ii) một tầng kết hợp học cách xếp hạng lại từ các điểm đó. Cách tổ chức này gần với kiến trúc hai giai đoạn *candidate generation → ranking* của YouTube [6] và ý tưởng *stacked generalization* [22].

Với một người dùng $u$ và ứng viên $i$, dạng lai tuyến tính tổng quát là:

$$
s(u,i)=\sum_{m=1}^{M} w_m \,\phi_m\!\left(s_m(u,i)\right)
$$

trong đó $s_m(u,i)$ là điểm thô của nhánh $m$, $\phi_m(\cdot)$ là phép chuẩn hóa/biến đổi đặc trưng, và $w_m$ là trọng số (cố định hoặc học được).

Ba cách trộn không tham số dùng làm đối chứng:

- **Z-score theo từng người dùng:** chuẩn hóa điểm mỗi nhánh trên 101 ứng viên rồi cộng có trọng số
  $$
  \tilde{s}_m(u,i)=\frac{s_m(u,i)-\mu_{u,m}}{\sigma_{u,m}+\epsilon}, \qquad s(u,i)=\sum_m w_m \tilde{s}_m(u,i).
  $$
- **Thứ hạng chuẩn hóa:** thay điểm bằng $\phi_m(u,i)=\mathrm{rank}_m(i)/(N_{cand}-1)$ để giảm ảnh hưởng khác thang điểm.
- **RRF** [5]: $\mathrm{RRF}(u,i)=\sum_m \dfrac{1}{k+\mathrm{rank}_m(i)},\; k=60$, chỉ dùng thứ hạng nên không cần hiệu chỉnh thang điểm.

Với tầng học được, bài toán xếp hạng lại có ba họ hàm mất mát [3]: *pointwise* (hồi quy/phân loại từng điểm), *pairwise* (đúng thứ tự từng cặp) và *listwise* (tối ưu cả danh sách). Với đúng một đáp án dương trong $N$ ứng viên, listwise softmax cross-entropy coi đáp án $i^+$ là lớp đích:

$$
\mathcal{L}_{listwise}(u)= -\log \frac{\exp(f_\theta(x_{u,i^+}))}{\sum_{i \in C_u}\exp(f_\theta(x_{u,i}))}
$$

Hàm này phạt trực tiếp khi đáp án không đứng đầu danh sách. Ngoài mạng nơ-ron, các bộ xếp hạng cây như LambdaMART/LightGBM [1, 13] là đối chứng mạnh cho tầng rerank vì học được tương tác phi tuyến giữa đặc trưng.

## 2.6 Giao thức và độ đo đánh giá

Để đánh giá một hệ gợi ý, phải giấu một phần tương tác khỏi mô hình lúc huấn luyện rồi xem mô hình có đoán lại được phần đó không. Cách giấu quyết định con số cuối cùng không kém gì bản thân mô hình, và tên gọi của các cách chia hay bị dùng lẫn nên nhóm trình bày rõ ở đây.

### 2.6.1 Chiến lược chia dữ liệu: leave-N-out theo thời gian

**Leave-N-out theo thời gian (leave-last-N-out).** Với mỗi người dùng $u$ có $n_u$ tương tác đã sắp theo thời gian, $N$ tương tác cuối cùng được giấu làm tập kiểm tra, $N$ tương tác ngay trước đó làm tập validation, và $n_u - 2N$ tương tác còn lại làm tập huấn luyện. Khi $N = 1$ cách chia này thường được gọi là *leave-one-out* hay *leave-last-one-out*. Mô hình nhận lịch sử của người dùng rồi phải dự đoán tương tác kế tiếp, nên cách chia này mô phỏng đúng tình huống triển khai thật: biết quá khứ, đoán hành động tiếp theo [12].

Cần phân biệt với hai thứ có tên gần giống. Thứ nhất là *leave-one-out cross-validation* (LOOCV) trong học máy cổ điển, nơi mỗi mẫu lần lượt được giữ ra để kiểm tra và mô hình được huấn luyện lại $n$ lần; ở hệ gợi ý cách này quá tốn kém và không tôn trọng thứ tự thời gian. Thứ hai là chia ngẫu nhiên theo tương tác, nơi các tương tác bị giấu được chọn tùy ý; cách này có thể đưa thông tin tương lai vào tập huấn luyện (mô hình thấy tương tác sau rồi đoán tương tác trước) và làm số liệu đẹp hơn thực tế. Một cách khác là chia toàn cục theo mốc thời gian (mọi tương tác sau ngày $T$ là test), phản ánh việc triển khai tốt hơn nhưng khiến nhiều người dùng không có tương tác nào trong tập test.

**Vì sao nhóm chọn $N = 1$.** Nhóm cân nhắc theo năm lý do, trong đó ba lý do đầu có số liệu từ dữ liệu của nhóm (Bảng 2.1).

- **Giữ đủ dữ liệu huấn luyện.** Sau lọc 5-core, mỗi người dùng có ít nhất 5 tương tác. Với $N = 1$, người dùng ít tương tác nhất vẫn còn $5 - 2 = 3$ tương tác để huấn luyện. Với $N = 2$, người dùng có đúng 5 tương tác chỉ còn 1; với $N = 3$, những người dùng có 6 tương tác trở xuống (35,9% ở Books và 45,7% ở Electronics) không còn tương tác nào để huấn luyện.
- **Nhóm người dùng thưa chiếm tỉ lệ lớn.** Trong dữ liệu của nhóm, 21,3% người dùng Books và 27,8% người dùng Electronics có đúng 5 tương tác. Chọn $N$ lớn đồng nghĩa với việc bỏ rơi chính nhóm này.
- **Một đáp án cho mỗi người dùng.** Khi chỉ có một sản phẩm đúng, HR@K trùng với Recall@K và các độ đo ở phần dưới có công thức gọn, không phải chuẩn hóa theo số đáp án. Với $N > 1$ phải dùng Recall@K chia theo $\min(K, N)$ hoặc một cách chuẩn hóa tương tự, và các nghiên cứu khó so sánh với nhau hơn.
- **Khả năng so sánh với tài liệu.** SASRec, BERT4Rec và Caser đều dùng leave-last-one-out, nên cách chia của nhóm đặt cạnh được với các bài đó về mặt thủ tục (không so sánh trực tiếp số tuyệt đối khi khác giao thức/mẫu âm).
- **Tập test đủ lớn.** Vì mỗi người dùng chỉ góp một đáp án, độ nhiễu của từng người dùng lớn, nhưng với hơn hai triệu người dùng thì độ nhiễu tổng thể nhỏ (khoảng tin cậy chỉ rộng cỡ $\pm 0,0005$).

**Bảng 2.1:** Ảnh hưởng của $N$ lên lượng dữ liệu huấn luyện ($n$ là số tương tác của người dùng sau lọc 5-core)

| $N$ | Mục train còn lại khi $n = 5$ | Mục train còn lại khi $n = 7$ | Tỉ lệ người dùng còn $\le 1$ mục train (Books / Electronics) |
|---:|---:|---:|---:|
| 1 | 3 | 5 | 0% / 0% |
| 2 | 1 | 3 | 21,3% / 27,8% |
| 3 | không chia được | 1 | 46,5% / 57,8% |

Cách chia $N = 1$ cũng có mặt trái. Một sản phẩm duy nhất khó đại diện cho sở thích của người dùng: người dùng có thể mua nó chỉ vì tình cờ, và các sản phẩm khác cũng hợp lý bị tính là sai. Ngoài ra, thứ tự trong chuỗi phụ thuộc vào dấu thời gian, mà dấu thời gian của dữ liệu Amazon chỉ chính xác đến ngày, nên nhiều tương tác trong cùng một ngày có thứ tự do cách sắp xếp quyết định.

### 2.6.2 Giao thức xếp hạng và độ đo

Với mỗi người dùng, đáp án là sản phẩm tương tác cuối cùng (tập test) và các mô hình xếp hạng nó cùng với một tập sản phẩm khác. Có hai giao thức. Giao thức xếp hạng toàn danh mục so đáp án với mọi sản phẩm người dùng chưa tương tác; đây là cách sát thực tế nhất nhưng tốn kém, vì với 930.677 sản phẩm và hơn hai triệu người dùng, mỗi mô hình phải chấm hàng nghìn tỉ cặp. Giao thức lấy mẫu chỉ so đáp án với một số sản phẩm âm chọn ngẫu nhiên; trong đề tài này là 100, gọi là 1+100, theo cách của bài báo SASRec [12].

Krichene và Rendle [15] chỉ ra rằng các độ đo trên tập lấy mẫu có thể làm sai lệch cả giá trị tuyệt đối lẫn thứ tự giữa các mô hình, vì tập âm lấy ngẫu nhiên dễ hơn nhiều so với toàn danh mục. Hệ quả cho báo cáo này có hai điều. Một là kết quả của hai giao thức không được so sánh trực tiếp. Hai là mọi con số phải ghi rõ giao thức, và mọi so sánh giữa các mô hình phải dùng cùng một ma trận ứng viên.

Với $r_u$ là hạng (bắt đầu từ 1) của đáp án:

$$
\mathrm{HR@K} = \frac{1}{|U|}\sum_u \mathbf{1}[r_u \le K] \tag{2.4}
$$

$$
\mathrm{NDCG@K} = \frac{1}{|U|}\sum_u \frac{\mathbf{1}[r_u \le K]}{\log_2(r_u + 1)} \tag{2.5}
$$

$$
\mathrm{MRR} = \frac{1}{|U|}\sum_u \frac{1}{r_u} \tag{2.6}
$$

HR@K đo khả năng đáp án nằm trong top-$K$; NDCG@K [11] và MRR thưởng nhiều hơn khi đáp án gần đầu danh sách. Hai độ đo có thể xếp hạng mô hình khác nhau — đúng là trường hợp ALS/SASRec trong đề tài. Để biết chênh lệch có vượt dao động chọn mẫu người dùng không, nhóm bootstrap có hoàn lại 2.000 lần và lấy CI 95% [7].

Đề cương còn liệt kê Precision@K, Recall@K và MAP. Với giao thức 1+100, mỗi user có đúng một item liên quan nên $\mathrm{Recall@K} = \mathrm{HR@K}$, $\mathrm{Precision@K} = \mathrm{HR@K}/K$, còn $\mathrm{MAP@K} = 1/r$ nếu $r \le K$ và bằng 0 nếu ngược lại — tức trùng MRR@K trong trường hợp này. Các độ đo đó suy ra trực tiếp từ HR và MRR, nên báo cáo giữ HR, NDCG và MRR làm bộ độ đo chính.

## 2.7 Dữ liệu Amazon và lọc k-core

Dữ liệu là đánh giá sản phẩm Amazon do nhóm McAuley công bố [17], rất thưa và lệch: phần lớn người dùng chỉ có một hoặc hai đánh giá. Để mỗi người dùng và mỗi sản phẩm đủ tương tác, thông lệ là lọc k-core: lặp loại user có ít hơn $k$ tương tác và item có ít hơn $k$ tương tác cho đến khi hội tụ. Phần 4.1 mô tả quá trình với $k = 5$.

## 2.8 Nhận xét

Ba điểm làm cơ sở thiết kế: (i) ALS và SASRec thuộc hai họ khác nhau, điểm nằm trên thang đo khác nhau nên cần chuẩn hóa theo từng người dùng trước khi kết hợp; (ii) giao thức lấy mẫu dễ hơn toàn catalog nên mọi so sánh phải đặt trên cùng ma trận ứng viên và ghi rõ giao thức; (iii) bộ kết hợp có tham số phải học trên dữ liệu không dùng để đánh giá cuối cùng.

---

# CHƯƠNG 3. DỮ LIỆU

## 3.1 Dữ liệu

### 3.1.1 Nguồn dữ liệu và lọc 5-core hai chiều (hai lượt)

```mermaid
flowchart TD
    A["TRƯỚC XỬ LÝ — raw<br/>71.737.662 dòng · 6 cột"] --> B["LƯỢT 1 — gộp Books + Electronics<br/>dedup (user,item) giữ lần mới nhất<br/>5-core 2 chiều toàn cục, lặp đến hội tụ"]
    B --> C["SAU 5-CORE TOÀN CỤC<br/>37.356.341 dòng · vẫn 6 cột<br/>2.807.579 user · 930.940 item"]
    C --> D["LƯỢT 2 — 5-core riêng từng domain<br/>sort theo unixReviewTime trong user<br/>leave-last-out, thêm cột split"]
    D --> E["SAU SPLIT<br/>33.800.272 dòng · 7 cột = 6 gốc + split<br/>930.677 item"]
    E --> T["TRAIN 28.648.452 (84,8%) — i1…i(n-2)"]
    E --> V["VAL 2.575.910 (7,6%) — i(n-1)"]
    E --> TE["TEST 2.575.910 (7,6%) — i_n"]
```

Lọc 5-core được áp dụng **hai lượt**: (1) 5-core hai chiều trên toàn bộ Books + Electronics sau dedup để loại user/item có ít hơn 5 tương tác, lặp đến hội tụ (10 vòng, `New Data/kcore_history.json`) cho 37.356.341 dòng; (2) khi dựng tập chia split, áp tiếp 5-core **riêng trong từng domain** (`user_cnt >= 5` và `item_cnt >= 5` theo domain, `split_metadata.json`), rồi mới lấy hai tương tác cuối làm val/test. Chính lượt 2 làm số dòng giảm từ 37.356.341 xuống 33.800.272 và số item từ 930.940 xuống 930.677.

**Bảng 3.1:** Schema dữ liệu tương tác (raw / sau 5-core / sau split)

| Bộ dữ liệu | Số dòng | Số cột | Cột |
|---|---:|---:|---|
| Raw (trước xử lý) | 71.737.662 | 6 | `item_key`, `reviewerID`, `asin`, `rating`, `unixReviewTime`, `domain` |
| Sau 5-core toàn cục (lượt 1) | 37.356.341 | 6 | giống raw (6 cột trên) |
| Sau 5-core từng domain + split (lượt 2) | 33.800.272 | 7 | 6 cột trên + `split` ∈ {`train`,`val`,`test`} |

| # | Cột | Kiểu | Ý nghĩa |
|---:|---|---|---|
| 1 | `item_key` | string | Khóa sản phẩm, dạng `domain::asin` |
| 2 | `reviewerID` | string | Mã người dùng Amazon |
| 3 | `asin` | string | Mã sản phẩm Amazon |
| 4 | `rating` | double | Điểm đánh giá (không dùng để lọc tín hiệu) |
| 5 | `unixReviewTime` | int64 | Thời gian đánh giá, dùng để sắp xếp |
| 6 | `domain` | string | `Books` hoặc `Electronics` |
| 7 | `split` | string | `train` / `val` / `test` (chỉ có sau bước leave-one-out) |

`user_idx`/`item_idx` không nằm trong parquet; chúng chỉ xuất hiện ở bước prep npz dạng mảng compact. Sơ đồ và schema đầy đủ: `docs/results/data_pipeline.md`, `docs/assets/data_pipeline.png`.

Chia split theo **từng user**, không phải mốc thời gian toàn cục: sau sort, hai tương tác cuối là val và test, phần còn lại là train. **Bảng 3.2:** Số liệu sau split theo domain (`split_metadata.json`):

| Domain | User-domain rows | Item | Train | Val | Test | Tổng dòng |
|---|---:|---:|---:|---:|---:|---:|
| Books | 1.863.213 | 743.625 | 23.507.254 | 1.863.213 | 1.863.213 | 27.233.680 |
| Electronics | 712.697 | 187.052 | 5.141.198 | 712.697 | 712.697 | 6.566.592 |
| **Gộp** | **2.575.910** | **930.677** | **28.648.452** | **2.575.910** | **2.575.910** | **33.800.272** |

### 3.1.2 Giải thích chuỗi số người dùng

Ba con số dễ bị hiểu nhầm cần đọc cùng nhau:

- **2.807.579** là số user duy nhất sau lượt 1 (5-core toàn cục), **trước** lượt 2 và split (37.356.341 dòng).
- **2.575.910** là số *dòng user–domain* sau split = 1.863.213 (Books) + 712.697 (Electronics). Một người dùng xuất hiện ở cả hai domain được đếm ở cả hai, nên con số này không phải số người duy nhất.
- **2.428.022** là số user test duy nhất được đưa vào chấm sau khi gộp hai domain theo `item_key`, ánh xạ sang `user_idx`/`item_idx` dạng compact và qua các kiểm tra đầu vào (không NaN, chỉ số hợp lệ, có đủ lịch sử/ứng viên). Đây là `N` của mọi bảng kết quả và CI95.

Như vậy không có mâu thuẫn: "sau 5-core toàn cục" là mốc trước split (37.356.341 dòng), "sau 5-core từng domain + split" là mốc user–domain (33.800.272 dòng), còn "tập đánh giá" là mốc compact sau khi gộp và lọc gate.

### 3.1.3 Pipeline dữ liệu nội dung (SBERT) và lý do không chia train riêng

```mermaid
flowchart TD
    M["METADATA SẢN PHẨM — nguynteo/mateea<br/>combined_cb_prep/meta_text.parquet<br/>(tách riêng khỏi train_reviews.parquet)"] --> A["ÁNH XẠ CHÍNH XÁC item_idx (1..930.677)<br/>pd.factorize(sort=False) từ minhteonguyn/data-prep<br/>Books: 1..743.625 · Electronics: 743.626..930.677"]
    A --> C["KIỂM TRA COVERAGE<br/>Books: 743.554/743.625 (99,99%)<br/>Electronics: 186.934/187.052 (99,94%)<br/>Tổng: 930.488/930.677 (99,98%)"]
    C --> E["ENCODE BẰNG SBERT ĐÓNG BĂNG<br/>all-MiniLM-L6-v2 · 384 chiều · L2-norm · fp16<br/>max_seq_length = 128 · 2×T4 GPU"]
    E --> U["HỒ SƠ USER (dùng chung split leave-last-out)<br/>Val: mean vector của lịch sử tr<br/>Test: mean vector của lịch sử tr + va (loại đáp án)"]
    U --> S["COSINE SCORE TRÊN CANDIDATE 1+100 (seed 2027)<br/>sbert_clean_val_scores_fp16.npy<br/>sbert_clean_test_scores_fp16.npy"]
```

**Bảng 3.3:** Schema metadata cho nhánh SBERT (`nguynteo/mateea`, `combined_cb_prep/meta_text.parquet`)

| # | Cột | Kiểu dữ liệu | Mô tả |
|---:|---|---|---|
| 1 | `item_key` | string | Khóa sản phẩm gộp (`domain::asin`), ưu tiên dùng để khớp `item_idx` 1..930.677 |
| 2 | `asin` | string | ID sản phẩm Amazon (dùng khi không có `item_key`) |
| 3 | `domain` / `category` | string | Miền dữ liệu (`Books`/`Electronics`), dùng khi khớp bằng `domain + asin` |
| 4 | `meta_text` (hoặc `product_text`/`text`/`combined_text`/`content`) | string, nullable | Trường text gộp của sản phẩm; nếu có thì dùng trực tiếp để encode SBERT |
| 5 | `title` | string, nullable | Tên sản phẩm (fallback khi không có cột text gộp) |
| 6 | `brand` | string, nullable | Thương hiệu (fallback) |
| 7 | `description` | string/array, nullable | Mô tả sản phẩm (fallback) |
| 8 | `feature` | string/array, nullable | Đặc điểm/bullet sản phẩm (fallback) |
| 9 | `categories` | string/array, nullable | Danh mục sản phẩm (fallback) |

*Lưu ý:* Đây là schema theo logic đọc của `Kaggle/kernels/sbert_clean_930k/sbert_clean_930k.py` (chọn cột động). `meta_text.parquet` không có local trong repo nên kiểu dữ liệu/cột thực tế cần xác nhận từ log `meta_text columns` của lần chạy. SBERT chỉ **encode đóng băng** (không fine-tune), và dữ liệu này tách khỏi `train_reviews.parquet` để tránh rò rỉ.

**Bảng 3.4:** Pipeline xử lý dữ liệu content-based cho SBERT (encode, không fine-tune)

| Bước | Đầu vào | Xử lý | Đầu ra |
|---:|---|---|---|
| 1 | `meta_text.parquet` | Đọc metadata sản phẩm (tách khỏi `train_reviews.parquet`) | Bảng metadata thô |
| 2 | Metadata + map item | Dựng map `item_key → item_idx` (1..930.677) bằng `pd.factorize(sort=False)`, thứ tự Books rồi Electronics | `item_idx` khớp catalog |
| 3 | Cột khóa + cột text | Chọn khóa (`item_key` hoặc `domain+asin`); chọn text gộp hoặc ghép fallback (`title/brand/description/feature/categories`), `fillna("")` | Text mỗi sản phẩm |
| 4 | Text đã map | Nối text theo `item_idx`; item thiếu giữ rỗng | Coverage 930.488/930.677 (99,98%) |
| 5 | Text sản phẩm | Encode `all-MiniLM-L6-v2` (đóng băng), 384 chiều, L2-norm, fp16, `max_seq_length=128`, 2×T4 | `sbert_clean_item_emb_fp16.npy` |
| 6 | Embedding item + lịch sử user | User profile = mean vector lịch sử (`val`: `tr`; `test`: `tr+va`, không chứa target); cosine trên candidate 1+100 (seed 2027) | `sbert_clean_{val,test}_scores_fp16.npy` |

**Vì sao cách chia dữ liệu cho nhánh content là hợp lý và không gây rò rỉ?**

1. **Dùng bộ mã hóa pretrained đóng băng (frozen):** `all-MiniLM-L6-v2` không được *fine-tune* trọng số trên tập dữ liệu Amazon, nên **không cần chia train/val/test riêng cho text**. Mỗi sản phẩm chỉ cần được biểu diễn một lần bằng vector ngữ nghĩa 384 chiều từ mô tả tĩnh của sản phẩm.
2. **Dùng chung split tương tác `leave-last-out` với ALS và SASRec:** khi tính điểm cho từng người dùng, *hồ sơ user* chỉ lấy trung bình vector các sản phẩm trong **lịch sử được phép thấy** (`val`: `tr`; `test`: `tr + va`), tuyệt đối không đưa sản phẩm đáp án vào hồ sơ user. Nhờ vậy, SBERT được đánh giá trên cùng 2.428.022 người dùng và cùng ma trận ứng viên `1+100` (seed `2027`) để so sánh công bằng với ALS, SASRec và BPR-MF.
3. **Tách riêng metadata khỏi review:** pipeline sạch sử dụng `combined_cb_prep/meta_text.parquet` (mô tả/metadata sản phẩm), tách riêng khỏi `train_reviews.parquet`, tránh việc nội dung đánh giá của tương tác tương lai (val/test) vô tình lọt vào vector sản phẩm. *(Lưu ý kiểm toán: cần lưu thêm log danh sách cột thực tế của `meta_text.parquet` trong lần chạy lại tiếp theo.)*
4. **Học trọng số kết hợp vẫn tuân thủ `val → test`:** các tầng kết hợp chứa SBERT (`Early`, `Listwise`, `In-Block Gated`) chỉ được huấn luyện trên `500.000` user tập `val`, sau đó đóng băng và chấm trên `full test` đúng một lần.

*(Lưu ý: nếu về sau fine-tune SBERT trên review/cặp tương tác, bắt buộc phải chia train riêng cho text và tuyệt đối chỉ dùng review thuộc tập `train`.)*


# CHƯƠNG 4. XÂY DỰNG MÔ HÌNH ĐỀ XUẤT

## 4.1 Tổng quan hướng tiếp cận

Mô hình triển khai trong demo gồm hai giai đoạn. ALS và SASRec độc lập chấm điểm cho tập ứng viên của mỗi người dùng; một MLP nhỏ nhận các đặc trưng rút từ hai bộ điểm và cho điểm lai để xếp hạng lại. Hai nhánh mở rộng — BPR-MF (mục 6.3.6) và SBERT sạch (mục 4.8, 5.3.5) — đã được kiểm định riêng trên cùng tập test sạch và cho cải thiện lớn, hiện đang được ghi nhận riêng trước khi hợp nhất 4 nhánh vào demo.

Ba lý do chọn kiến trúc hai giai đoạn thay vì huấn luyện chung từ đầu: (1) mỗi thành phần có thể kiểm tra riêng nên khi số liệu bất thường dễ khoanh vùng lỗi; (2) tầng kết hợp chỉ 705 tham số, huấn luyện vài phút trên CPU; (3) có thể thay một nhánh bằng nhánh khác mà không huấn luyện lại phần còn lại.

## 4.2 Hai mô hình cơ sở

**Bảng 4.1:** Siêu tham số của các thành phần trong mô hình chốt

| Thành phần | Siêu tham số | Ghi chú |
|---|---|---|
| ALS | 64 nhân tố, reg 0,05, ≤ 40 vòng, seed 42 | `implicit` trên CPU, train trên 28.648.452 dòng |
| SASRec | 1 head, 2 block, $d = 64$, $L = 50$, dropout 0,2 | batch 1.024, lr 1e-3, weight decay 1e-4, chọn epoch 6 (HR@10 val 0,7421) |
| SBERT | `all-MiniLM-L6-v2`, 384 chiều, L2-norm, fp16 | Đóng băng; user profile = mean vector lịch sử (`tr`/`tr+va`) |
| Listwise MLP (chọn) | 14 → 64 → 1, GELU, dropout 0,1 | 1.025 tham số, AdamW lr 1e-3, wd 1e-4 (`listwise_mlp_3b_sbert`) |
| Huấn luyện MLP | 10 epoch, batch 512 user, seed 42 | fit trên val, không dùng test; chấm test 1 lần |
| Ứng viên | 1 đúng + 100 âm | loại item đã xuất hiện trong train, val và history test; seed 2027 |

Với ALS, mỗi tương tác train là quan sát dương, điểm $(u,i)$ là tích vô hướng. Với SASRec, số item trong embedding là 930.677, bằng đúng catalog gộp. Cấu hình chấm phải khớp cấu hình huấn luyện (1 head, 2 block, max length 50).

## 4.3 Tập ứng viên và giao thức chấm điểm

Với mỗi user $u$ trong tập đánh giá, tập ứng viên $C_u$ gồm item đáp án ở cột 0 và 100 item âm lấy ngẫu nhiên đồng đều trên 930.677 sản phẩm, sau khi loại item user đã tương tác. Seed 2027; ma trận ứng viên tạo **một lần và dùng chung** cho ALS, SASRec và mọi biến thể lai — nếu mỗi mô hình lấy mẫu riêng, chênh lệch sẽ lẫn với may rủi chọn mẫu âm.

Hai quy tắc tạo nên tính sạch của quy trình:

1. **Lịch sử đầu vào:** val dùng history = train; test dùng history = train + val, không dùng lịch sử chứa đáp án test. Item đáp án bị loại khỏi history (trường hợp trùng do mua lại chiếm ~0,15%, xem mục 6.2).
2. **Dữ liệu học của tầng kết hợp:** chỉ fit trên điểm validation. Điểm test đưa vào mô hình đã đóng băng để chấm **đúng một lần**. Khi hai điểm bằng nhau, xếp theo quy tắc nghiêm ngặt (đáp án chỉ tính đứng trước khi có điểm cao hơn thực sự).

## 4.4 Đặc trưng đầu vào của tầng kết hợp

Gọi $s_S, s_A, s_B$ là điểm SASRec/ALS/SBERT; $r_S, r_A, r_B$ là thứ hạng của ứng viên theo từng nhánh (hạng 1 cao nhất). Z-score được tính riêng cho từng người dùng trên 101 ứng viên:

$$
z_m(u,i) = \frac{s_m(u,i) - \mu_m(u)}{\sigma_m(u) + \varepsilon},\quad m \in \{S, A, B\} \tag{3.1}
$$

**Bảng 4.2:** 14 đặc trưng đầu vào của model được chọn (`listwise_mlp_3b_sbert`)

| # | Đặc trưng | Ý nghĩa |
|---:|---|---|
| 1 | SAS z | Z-score điểm SASRec theo người dùng |
| 2 | ALS z | Z-score điểm ALS theo người dùng |
| 3 | SBERT z | Z-score điểm cosine SBERT theo người dùng |
| 4 | SAS rank | Thứ hạng theo SASRec ($r_S$) |
| 5 | ALS rank | Thứ hạng theo ALS ($r_A$) |
| 6 | SBERT rank | Thứ hạng theo SBERT ($r_B$) |
| 7 | SAS RRF60 | RRF ($k=60$) của SASRec |
| 8 | ALS RRF60 | RRF ($k=60$) của ALS |
| 9 | SBERT RRF60 | RRF ($k=60$) của SBERT |
| 10 | rank gap (S-A) | Hiệu thứ hạng SASRec - ALS |
| 11 | rank product (S,A) | Tích thứ hạng đã chuẩn hóa SASRec/ALS |
| 12 | sr - br | Hiệu thứ hạng SASRec - SBERT |
| 13 | ar - br | Hiệu thứ hạng ALS - SBERT |
| 14 | log(1 + độ dài lịch sử) | Log độ dài lịch sử `tr+va` |

Các đặc trưng chéo và `log1p(hist_len)` cho phép mô hình học khi nào nên tin nhánh nào (ví dụ SASRec mạnh hơn với lịch sử dài, SBERT hữu ích khi tín hiệu tương tác yếu). Bản 2 nhánh demo chỉ dùng 9 đặc trưng (bỏ 3 đặc trưng SBERT và 2 hiệu rank với SBERT).

## 4.5 Bộ kết hợp listwise MLP

$$
\hat{s}(u,i) = w_2^{\mathsf T}\,\mathrm{GELU}(W_1 x_{ui} + b_1) + b_2 \tag{3.2}
$$

Model được chọn là **`listwise_mlp_3b_sbert`** (ALS + SASRec + SBERT, 14 đặc trưng). $W_1$ có kích thước $64 \times 14$, dropout 0,1 sau GELU [8], tổng tham số $14\cdot64 + 64 + 64\cdot1 + 1 = 1025$. $\hat{s}$ chưa chuẩn hóa; softmax trên 101 ứng viên với đáp án là lớp đích cho listwise cross-entropy. AdamW [16] lr 1e-3, weight decay 1e-4, 10 epoch, batch 512 user, seed 42; fit trên val, chấm test một lần.

**Kiến trúc model được chọn (`listwise_mlp_3b_sbert`, 3 nhánh):**

```mermaid
flowchart LR
    U["User u + lịch sử<br/>(val: train · test: train+val)"] --> ALS["ALS<br/>điểm s_A(u,i)"]
    U --> SR["SASRec<br/>điểm s_S(u,i)"]
    U --> SB["SBERT<br/>cosine s_B(u,i)<br/>(user = mean vector lịch sử)"]
    C["Tập ứng viên C_u<br/>1 đúng + 100 âm"] --> ALS
    C --> SR
    C --> SB

    ALS --> F["Tạo 14 đặc trưng / ứng viên<br/>z_S, z_A, z_B<br/>rank_S, rank_A, rank_B<br/>RRF60_S, RRF60_A, RRF60_B<br/>rank_gap(S-A), rank_product(S,A)<br/>sr-br, ar-br, log1p(hist_len)"]
    SR --> F
    SB --> F

    F --> L1["Linear(14, 64) + bias"]
    L1 --> G["GELU"]
    G --> D["Dropout(0.1)"]
    D --> L2["Linear(64, 1) + bias"]
    L2 --> SC["Điểm rerank ŝ(u,i)"]
    SC --> SM["Softmax trên 101 ứng viên<br/>Listwise CE (target = item đúng)"]
    SM --> R["Xếp hạng top-K"]
```

> Ghi chú: bản đóng gói trong demo hiện tại là `listwise_mlp_10ep` (2 nhánh, 9 đặc trưng, 705 tham số, không có nhánh SBERT). Sơ đồ trên là kiến trúc model được chọn theo kết quả offline.

## 4.6 Thuật toán và hai chế độ suy luận

**Huấn luyện/chấm offline:** (1) nạp điểm ALS/SASRec sạch `[N, 101]` trên val và test; (2) tạo chín đặc trưng từ cùng ma trận ứng viên; (3) fit MLP trên val; (4) freeze và chấm test một lần; (5) tính HR/NDCG/MRR và bootstrap CI95.

**Suy luận trực tuyến trong demo** (`app/src/serving/listwise_service.py`): khi người dùng nhập history, ALS tạo vector user giả = trung bình embedding các item trong history, lấy pool ứng viên bằng tích vô hướng trên item factors, SASRec chấm cùng history, rồi MLP listwise xếp hạng lại pool. History rỗng hoặc dưới 5 item → most-popular. Đây là **xấp xỉ phục vụ**: user vector không phải ALS factor đã fit và pool không phải ma trận 1+100 cố định, nên thứ hạng demo minh họa luồng suy luận, không thay thế bảng số liệu mục 6.2.

## 4.7 Các biến thể đối chứng

| Nhóm | Biến thể | Vai trò |
|---|---|---|
| Không học | rank ALS-SASRec, z-score ALS-SASRec (α = 0,25), RRF60 equal | Mốc chi phí thấp |
| Trộn tĩnh chọn α trên val | RRF60 grid alpha 0,2 | So với grid search đơn giản |
| Học gọn | Early MLP 6 feat, 5 epoch | Đối chứng compact, đã bão hòa |
| Học đầy đủ (2 nhánh) | Listwise MLP 10ep 9 feat | **Model chốt đang chạy trong demo** |
| Học mở rộng (3 nhánh) | Listwise MLP + BPR 10ep 12 feat (200k val) | **Mạnh nhất về offline** (mục 6.3.6), chưa tích hợp demo |
| Học mạnh khác | LGBM ranker 9 feat | Đối chứng HR@10 nhỉnh hơn bản 2 nhánh |
| Baseline sạch khác | BPR-MF 64 nhân tố | Đối chứng đơn lẻ, sau đó được đưa vào hybrid 3 nhánh (mục 6.3.6) |
| Nội dung | SBERT 384 chiều (bản cũ lỗi) | Lệch ánh xạ Books-only, gần ngẫu nhiên (`0,0503`), loại bỏ |
| Nội dung (đã sửa) | SBERT 384 chiều (`nguynteo/mateea`, 99,98% cov) | Chạy lại sạch trên 4 kiểu fusion (`Late`, `Early`, `Listwise`, `In-Block Gated`), xem mục 4.8 & 5.3.5 |

## 4.8 Nhánh nội dung SBERT: từ lỗi ánh xạ đến kết quả sạch 99,98%

**Phiên bản đầu (lỗi ánh xạ, đã loại):** bộ vector cũ từ `nguynteo/meybert` chỉ chứa sản phẩm **Books** và lệch ánh xạ với catalog gộp 930.677 item, khiến điểm cosine trên tập ứng viên 1+100 chỉ đạt NDCG@10 ≈ **0,0503** (gần mức ngẫu nhiên `0,045`).

**Phiên bản sửa sạch (kernel `minhteonguyn/sbert-clean-930k-eval`):** dựng lại ánh xạ `item_idx` 1-based (`1..930.677`) từ `minhteonguyn/data-prep` bằng `pd.factorize(sort=False)` khớp `prepped_Books_Electronics_m0.npz` (`Books: 1..743.625`, `Electronics: 743.626..930.677`), đọc văn bản sản phẩm từ `nguynteo/mateea` (`combined_cb_prep/meta_text.parquet`) và mã hóa bằng `sentence-transformers/all-MiniLM-L6-v2` (384 chiều, L2-normalized, `fp16`). Coverage đạt **930.488 / 930.677 (99,98%)**, gồm Books **743.554 / 743.625 (99,99%)** và Electronics **186.934 / 187.052 (99,94%)** (`Kaggle/outputs/sbert_clean/sbert_clean_coverage.json`).

**Tích hợp 4 kiểu fusion (kernel `minhteonguyn/sbert-fusion-suite-clean`):** hồ sơ user là trung bình L2-norm vector các item trong lịch sử (`val`: `tr`, `test`: `tr+va`, không chứa đáp án). Từ điểm cosine SBERT trên đúng ma trận ứng viên 1+100 (seed `2027`), bổ sung 5 đặc trưng (`sbert_z`, `sbert_rank`, `sbert_rrf60`, `sr − br`, `ar − br`) và đánh giá đồng nhất trên 4 họ fusion: *Late Fusion tĩnh* (`RRF60`, `z-score`), *Early Fusion* (`BCE MLP`, 5 epoch), *Listwise Rerank* (`MLP`, 10 epoch), và *In-Block Gated Residual* (cộng có cổng `hc + sigmoid(gate) * hs`, 10 epoch). Chi tiết đầy đủ ở mục 6.3.5 và `docs/results/bao_cao_sbert.md`.

## 4.9 Độ phức tạp và khả năng tái lập

Tầng kết hợp 705 tham số; chi phí chủ yếu nằm ở ALS/SASRec được huấn luyện một lần. Mọi bước chấm đều có seed cố định (42 cho MLP, 2027 cho ứng viên), file cấu hình `model_demo/model_config.json` ghi rõ kiến trúc, đặc trưng, fit/scored-on và metric. Kết quả được chạy lại trên Kaggle T4×2 (mục 6.3.4). Artifact lớn nằm ngoài git, được kéo qua Git LFS; hướng dẫn tải và chạy demo ở `DEMO_REQUIREMENTS.md`.

---


# CHƯƠNG 5. THỰC NGHIỆM, ĐÁNH GIÁ VÀ DEMO

## 5.1 Thiết lập thực nghiệm

- Giao thức: 1+100, cùng ma trận ứng viên, seed 2027; history val = train, history test = `tr+va`.
- Tầng kết hợp fit trên toàn bộ val (2.428.022 user, `USE_FULL_VAL=True`), chấm test 2.428.022 user một lần.
- Bootstrap 2.000 lần trên user cho CI95; source `Kaggle/outputs/ci95_clean_models.json`.
- Máy chủ: CPU cho ALS/MLP; xác nhận lại trên Kaggle T4×2. Service demo chạy CPU, float16 + mmap, RAM ~8 GB.

## 5.2 Kết quả chính

**Bảng 5.1:** Kết quả trên tập test sạch (N = 2.428.022, giao thức 1+100, cùng ma trận ứng viên)

| Mô hình | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | MRR* |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALS (implicit CPU, aligned) | 0,6105 | 0,5098 | 0,6887 | 0,5351 | 0,7671 | 0,5549 | 0,4971 |
| SASRec (1 head) | 0,5876 | 0,4512 | 0,7070 | 0,4900 | 0,8112 | 0,5164 | 0,4342 |
| BPR-MF sạch (64 nhân tố, 5 epoch) † | 0,6376 | 0,5057 | 0,7444 | 0,5403 | 0,8363 | 0,5636 | 0,4868 |
| Trộn tĩnh z-score ALS-SASRec (α = 0,25) | 0,6328 | 0,5233 | 0,7222 | 0,5522 | 0,8059 | 0,5735 | 0,5090 |
| Early MLP 6 feat 5 ep (đối chứng gọn) | 0,6697 | 0,5488 | 0,7641 | 0,5794 | 0,8467 | 0,6004 | 0,5309 |
| **Listwise MLP 10ep (2 nhánh, chốt demo)** | 0,6728 | 0,5527 | **0,7661** | **0,5830** | 0,8479 | 0,6037 | 0,5348 |
| LGBM ranker (đối chứng 2 nhánh) | 0,6731 | 0,5521 | 0,7662 | 0,5823 | 0,8482 | 0,6031 | 0,5340 |
| Early MLP + BPR 5ep (3 nhánh, 200k val) ‡ | 0,6891 | 0,5663 | 0,7811 | 0,5962 | 0,8601 | 0,6162 | 0,5470 |
| **Listwise MLP + BPR 10ep (3 nhánh, 200k val) ‡** | 0,6909 | 0,5688 | 0,7829 | 0,5987 | 0,8616 | 0,6187 | 0,5497 |
| SBERT sạch đơn lẻ (99,98% cov) § | 0,3488 | 0,2541 | 0,4987 | 0,3022 | 0,7061 | 0,3545 | 0,2649 |
| Early MLP + SBERT 5ep (3 nhánh, 500k val) § | 0,7033 | 0,5792 | 0,7994 | 0,6104 | 0,8838 | 0,6318 | 0,5599 |
| Listwise MLP + SBERT 10ep (3 nhánh, 500k val) § | 0,7034 | 0,5806 | 0,8009 | 0,6122 | 0,8859 | 0,6338 | 0,5618 |
| **In-Block Gated + SBERT 10ep (3 nhánh, 500k val) §** | **0,7036** | **0,5805** | **0,8011** | **0,6122** | **0,8870** | **0,6340** | **0,5618** |

\* Nguồn MRR: `Kaggle/outputs/fusion_clean_report.json`, `Kaggle/outputs/ci95_clean_models.json`, `Kaggle/outputs/extra_rerankers_clean_saved.json`, `Kaggle/outputs/early_mlp_bpr_clean_200kval_report.json`, `Kaggle/outputs/hybrid_bpr_clean_200kval_report.json` và `Kaggle/bpr/bpr_clean_local_test.json`; bản checkpoint SASRec ghi MRR@10 = 0,4220 và MRR@20 = 0,4293, nên MRR phụ thuộc vào K và nguồn. Lưu ý thêm: `model_demo/model_config.json` ghi MRR của Listwise MLP 10ep là 0,5342, lệch nhẹ so với `ci95_clean_models.json` (0,5348). Kết luận chính dùng HR@10 và NDCG@10.

† BPR-MF được huấn luyện lại trên đúng ánh xạ của `prepped_Books_Electronics_m0.npz` (64 nhân tố, `SparseAdam lr = 5e-3`, batch 131.072, chọn epoch 5 trên val), rồi chấm 1 lần trên cùng ma trận ứng viên 1+100; nguồn `Kaggle/bpr/bpr_clean_local_test.json`. Khi đứng riêng, BPR-MF đạt HR@10 cao hơn ALS/SASRec nhưng NDCG@10 thấp hơn mọi biến thể lai.

‡ Kết quả mở rộng 3 nhánh (`SASRec + ALS + BPR`), fit trên 200.000 user val và chấm trên cùng full test `sasrec_clean_test_cands_i32.npy` đúng một lần: `early_mlp_bpr_5ep` (10 đặc trưng, 385 tham số, `BCEWithLogitsLoss`, 5 epoch, batch 1.024, seed 42; nguồn `Kaggle/outputs/early_mlp_bpr_clean_200kval_report.json`) và `listwise_mlp_bpr_10ep` (12 đặc trưng, 897 tham số, Listwise CE, 10 epoch, batch 512, seed 42; nguồn `Kaggle/outputs/hybrid_bpr_clean_200kval_report.json`). Hai mô hình này **chưa chạy bản full-val và chưa thay thế model trong `model_demo/`** (xem mục 6.3.6).

§ Kết quả sạch nhánh nội dung SBERT (mục 6.3.5, kernel `minhteonguyn/sbert-fusion-suite-clean`, nguồn `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`), coverage `930.488 / 930.677` (`99,98%`), fit trên `500.000` user val và chấm trên cùng full test `2.428.022` user. Các mô hình này **chưa tích hợp vào `model_demo/`** và đang chờ thí nghiệm ghép đủ 4 nhánh (`ALS + SASRec + BPR + SBERT`).

**Tiêu chí chốt:** trong nhóm 2 nhánh đã chạy full-val và triển khai demo, chọn mô hình có NDCG@10 cao nhất → Listwise MLP 10ep (0,5830). Không tuyên bố mô hình thắng mọi độ đo: LGBMRanker có HR@10 cao hơn 0,0001 nhưng NDCG thấp hơn và CI NDCG chồng lấp; listwise được chọn vì tối ưu mục tiêu xếp hạng, 705 tham số và không phụ thuộc runtime LightGBM. Khi mở rộng thêm BPR-MF (mục 6.3.6), hiệu năng offline tăng vượt bậc lên NDCG@10 = 0,5987 dù mới fit 200.000 user val.

## 5.3 Phân tích

### 5.3.1 Hai mô hình cơ sở bổ sung cho nhau

ALS mạnh hơn ở NDCG@10 (0,5351 so với 0,4900) nhờ xếp đáp án gần đầu thường xuyên hơn; SASRec mạnh hơn ở HR@10 (0,7070 so với 0,6887) và HR@20 (0,8112 so với 0,7671) nhờ đưa đáp án vào danh sách thường xuyên hơn nhưng đôi khi ở vị trí sâu hơn. Hai tín hiệu vì thế không trùng lắp hoàn toàn.

### 5.3.2 Trộn tĩnh so với trộn học được

Tốt nhất trong các công thức cố định là z-score α = 0,25: NDCG@10 = 0,5522, hơn ALS +0,0171. MLP 6 đặc trưng đã đạt 0,5794 (+0,0272 so với trộn tĩnh). Phần lớn lợi ích đến từ việc **học kết hợp**, không phải từ việc chọn hệ số thủ công.

### 5.3.3 Mức bão hòa và ý nghĩa của +0,00354

CI95 NDCG@10 (bootstrap 2.000 lần):

**Bảng 5.2:** Khoảng tin cậy 95% của NDCG@10 (bootstrap 2.000 lần)

| Mô hình | NDCG@10 | CI95 |
|---|---:|---|
| ALS | 0,5351 | [0,53454; 0,53563] |
| SASRec | 0,4900 | [0,48953; 0,49052] |
| z-score ALS-SASRec | 0,5522 | [0,55170; 0,55276] |
| Early MLP (6 feat, 5 ep) | 0,5794 | [0,57890; 0,57990] |
| Listwise MLP 10ep (2 nhánh, full val) | 0,5830 | [0,58244; 0,58346] |
| LGBM ranker (2 nhánh, 200k val) | 0,5823 | [0,58185; 0,58284] |
| Early MLP + BPR 5ep (3 nhánh, 200k val) | 0,5962 | [0,59570; 0,59672] |
| **Listwise MLP + BPR 10ep (3 nhánh, 200k val)** | 0,5987 | [0,59817; 0,59919] |
| Early MLP + SBERT 5ep (3 nhánh, 500k val) | 0,6104 | [0,60987; 0,61089] |
| Listwise MLP + SBERT 10ep (3 nhánh, 500k val) | 0,6122 | [0,61166; 0,61268] |
| **In-Block Gated + SBERT 10ep (3 nhánh, 500k val)** | **0,6122** | **[0,61166; 0,61269]** |

Delta NDCG@10 của Early MLP so với ALS là **+0,04433** [0,04410; 0,04455]; của Listwise MLP 10ep so với Early MLP là **+0,00354** [0,00345; 0,00363]. Các khoảng không chạm 0 nên có ý nghĩa thống kê trên mẫu test này, nhưng +0,0035 là hiệu ứng **nhỏ**; cần nói rõ để tránh phóng đại. Probe trên val cho thấy Early MLP 5→20 epoch chỉ +0,0008 và listwise 5→10 epoch chỉ +0,0003 NDCG@10: họ reranker ALS+SASRec đã bão hòa quanh 0,581–0,583.

### 5.3.4 Chạy lại trên Kaggle

Kernel `minhteonguyn/clean-rerank-2gpu-als-sasrec` (v5, T4×2) cho ALS/SASRec khớp local (0,6887/0,7070 HR@10). Bộ kết hợp học lệch nhẹ: Early MLP 0,7626/0,5765, listwise 0,7651/0,5814 so với 0,7641/0,5794 và 0,7661/0,5830 local. Độ lệch 0,001–0,002 cùng bậc với chênh giữa hai bộ kết hợp, nên kết luận "listwise hơn hẳn Early MLP" chỉ giữ ở mức khiêm tốn; kết luận "cả hai hơn hẳn ALS/SASRec" chắc chắn hơn.

### 5.3.5 Nhánh nội dung SBERT sạch (99,98% coverage) và so sánh 4 kiểu fusion

Sau khi sửa lỗi ánh xạ ở phiên bản cũ (`nguynteo/meybert`, `NDCG@10 ≈ 0,0503`), bộ embedding `all-MiniLM-L6-v2` mới (`nguynteo/mateea`, kernel `minhteonguyn/sbert-clean-930k-eval`) đạt coverage **930.488 / 930.677 (99,98%)** (`Books: 99,99%`, `Electronics: 99,94%`). Khi đứng riêng trên cùng giao thức `1+100` (`N = 2.428.022`), SBERT đạt **HR@10 = 0,4987 `[0,49812; 0,49934]`**, **NDCG@10 = 0,3022 `[0,30177; 0,30269]`**, **HR@20 = 0,7061**, **MRR = 0,2649** (gấp **~6,7×** mức ngẫu nhiên `0,045`).

Kết quả thử nghiệm trên 4 kiểu fusion (kernel `minhteonguyn/sbert-fusion-suite-clean`, fit `500k val` → full test `2.428.022`, bootstrap 2.000 lần, nguồn `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`):

| Kiểu fusion | Không SBERT (HR@10 / NDCG@10) | **+ SBERT (HR@10 / NDCG@10)** | Paired Δ HR@10 (CI95) | Paired Δ NDCG@10 (CI95) | Thắng / Hòa / Thua |
|---|---:|---:|---|---|---|
| Late tĩnh — RRF60 | `0,7243 / 0,5476` | `0,7363 / 0,5548` | `+0,01198 [+0,01181; +0,01214]` | `+0,00727 [+0,00711; +0,00743]` | `32,55% / 52,23% / 15,22%` |
| Late tĩnh — z-score | `0,7314 / 0,5577` | `0,7551 / 0,5716` | `+0,02376 [+0,02349; +0,02405]` | `+0,01386 [+0,01376; +0,01398]` | `26,34% / 61,96% / 11,70%` |
| Early MLP (BCE, 5 ep) | `0,7638 / 0,5798` | **`0,7994 / 0,6104`** | **`+0,03559 [+0,03523; +0,03595]`** | **`+0,03056 [+0,03032; +0,03081]`** | `34,72% / 46,56% / 18,71%` |
| Listwise MLP (10 ep) | `0,7656 / 0,5826` | **`0,8009 / 0,6122`** | **`+0,03522 [+0,03484; +0,03558]`** | **`+0,02956 [+0,02930; +0,02984]`** | `33,69% / 46,46% / 19,84%` |
| In-Block Gated (10 ep) | *(vs Listwise 2b)* | **`0,8011 / 0,6122`** | **`+0,03549 [+0,03513; +0,03586]`** | **`+0,02956 [+0,02930; +0,02983]`** | `34,56% / 46,16% / 19,28%` |

**Kết luận RQ2:** SBERT đóng góp **rất mạnh và nhất quán** trên cả 4 kiểu fusion (`avg_gate_activation = 0,5408` ở `In-Block Gated`). Mức tăng từ **SBERT (`+0,0296` NDCG@10)** gần **gấp đôi** mức tăng từ **BPR-MF (`+0,0157` NDCG@10)**, chứng tỏ tín hiệu khác phương thức (nội dung vs tương tác) bổ sung cho ALS/SASRec tốt hơn hẳn việc thêm một mô hình cộng tác khác. Lưu ý kiểm toán RQ3: nên xác nhận danh sách cột của `meta_text.parquet` trong `nguynteo/mateea` để bảo đảm chỉ chứa metadata sản phẩm, không lẫn `reviewText` của tập test.

### 5.3.6 Đối chứng BPR-MF và mở rộng hybrid 3 nhánh (ALS + SASRec + BPR)

BPR-MF [23] được huấn luyện lại trên đúng ánh xạ `user_idx`/`item_idx` của `prepped_Books_Electronics_m0.npz`, chỉ dùng lịch sử `tr_flat / tr_off` (không dùng đáp án val/test), chọn epoch tốt nhất trên val rồi chấm test một lần trên cùng ma trận 1+100. Khi đứng riêng, BPR-MF đạt **HR@10 = 0,7444 / NDCG@10 = 0,5403 / MRR = 0,4868** (Bảng 5.1) — cao hơn cả ALS và SASRec về HR@10 nhưng thấp hơn mọi tầng kết hợp về NDCG@10. Kiểm tra lại trực tiếp từ file `bpr_clean_test_scores_fp16.npy` cho HR@10 = 0,744491, NDCG@10 = 0,540477, MRR = 0,486984 (chênh nhẹ ~0,00015 do làm tròn `float16`).

**Hybrid 3 nhánh (`SASRec + ALS + BPR`, 12 đặc trưng, 897 tham số):** để kiểm chứng giả thuyết *"thêm nguồn tín hiệu xếp hạng mới (pairwise BPR) mới phá được mức bão hòa ~0,583 của họ 2 nhánh ALS + SASRec"*, nhóm thêm 3 đặc trưng từ BPR (`bpr_z`, `bpr_rank`, `bpr_rrf60`) vào bộ 9 đặc trưng cũ, giữ nguyên hoàn toàn siêu tham số và giao thức (`Linear(12,64) → GELU → Dropout(0,1) → Linear(64,1)`, `AdamW lr=1e-3, wd=1e-4, batch=512, 10 epoch, seed=42`, Listwise CE, strict tie-breaking):

- **Probe nhanh (`val = 50.000` user → full test):** `listwise_mlp_bpr_10ep` đạt HR@10 = **0,7820** / NDCG@10 = **0,5978** / MRR = **0,5487** (tăng `+0,0171` HR@10 và `+0,0164` NDCG@10 so với bản 2 nhánh cùng fit 50k val `0,7649 / 0,5814`).
- **Đối chứng 2×2 có CI95 (`val = 200.000` user → full test 2.428.022):**
  - `early_mlp_bpr_5ep` (10 đặc trưng, 385 tham số, `BCEWithLogitsLoss`, 5 epoch, batch 1.024, seed 42): HR@10 = **0,7811** `[0,78056; 0,78160]`, NDCG@10 = **0,5962** `[0,59570; 0,59672]`, MRR = **0,5470** (`Kaggle/outputs/early_mlp_bpr_clean_200kval_report.json`).
  - `listwise_mlp_bpr_10ep` (12 đặc trưng, 897 tham số, Listwise CE, 10 epoch, batch 512, seed 42): HR@10 = **0,7829** `[0,78233; 0,78337]`, NDCG@10 = **0,5987** `[0,59817; 0,59919]`, MRR = **0,5497** (`Kaggle/outputs/hybrid_bpr_clean_200kval_report.json`).

**Lập luận vì sao kết quả 2×2 này rất thuyết phục:**

1. **Chứng minh giả thuyết bão hòa (mục 6.3.3):** Ở họ 2 nhánh (ALS + SASRec), tăng epoch `5 → 20` chỉ thêm `+0,0008` NDCG@10 và `5 → 10` ở listwise chỉ thêm `+0,0003`. Nhưng khi bổ sung đúng 1 nguồn tín hiệu mới khác hàm mất mát (**BPR pairwise + item bias**), **cả hai kiến trúc đều tăng vọt**: `early_mlp` tăng **`+0,0170` HR@10 / `+0,0168` NDCG@10**, `listwise_mlp` tăng **`+0,0167` HR@10 / `+0,0157` NDCG@10**. Như vậy nút thắt nằm ở **sự đa dạng tín hiệu đầu vào**, không phải độ sâu mạng hay số epoch.
2. **Hàm mất mát Listwise thắng nhất quán:** Ở cả cấu hình 2 nhánh (`+0,00354` NDCG@10) lẫn cấu hình 3 nhánh (`+0,0025` NDCG@10, CI95 tách rời `[0,59817; 0,59919]` so với `[0,59570; 0,59672]`), mục tiêu xếp hạng toàn danh sách (`softmax cross-entropy`) đều vượt phân loại nhị phân từng điểm (`BCE`). Điều này phù hợp với lý thuyết vì bài toán đánh giá chọn 1 đáp án trong 101 ứng viên của cùng một người dùng.
3. **So sánh bảo thủ:** Bản 3 nhánh mới chỉ fit trên `200.000` user val (ít dữ liệu hơn ~12 lần so với `full val = 2.428.022` của bản 2 nhánh), nên mức thắng `+0,0157` NDCG@10 là **cận dưới bảo thủ**, không thiên vị mô hình mới.

**Kiểm tra chống rò rỉ và kiểm định bắt cặp (cùng 1 tập test):**

- Cả 3 ma trận điểm `sasrec / als / bpr` đều có shape `(2.428.022, 101)` trên cùng `sasrec_clean_test_cands_i32.npy`.
- Kiểm tra toàn vẹn trên 20.000 user đầu: `test col0 == te[-1]` đạt **1,000000**; số mẫu âm trùng đáp án (`neg == gt`) bằng **0**; tỷ lệ đáp án xuất hiện lại trong lịch sử `tr+va` là **67/20.000 (0,335%)**.
- **Paired bootstrap (2.000 lần) trên đúng cùng 200.000 user test** giữa bản 3 nhánh (`200k val`) và bản 2 nhánh (`full val`):
  - `OLD` (ALS + SASRec): HR@10 = 0,766310 / NDCG@10 = 0,582912
  - `NEW` (ALS + SASRec + BPR): HR@10 = **0,783505** / NDCG@10 = **0,599012**
  - **Δ HR@10 = +0,017195** `[+0,016305; +0,018150]`; **Δ NDCG@10 = +0,016100** `[+0,015519; +0,016672]`
  - **Tỉ lệ thắng / hòa / thua theo thứ hạng đáp án:** **29,72% / 54,90% / 15,38%** (số user cải thiện hạng gần gấp đôi số user giảm hạng).

> **Trạng thái tích hợp (tránh hiểu nhầm):** `listwise_mlp_bpr_10ep_200kval` (`0,7829 / 0,5987`) chỉ mạnh hơn bản 2 nhánh, **nhưng thấp hơn đáng kể bản `listwise_mlp_3b_sbert` (`0,8009 / 0,6122`, mục 6.3.5)** và chưa thay thế `model_demo/listwise_mlp_10ep.pt` đang phục vụ trong ứng dụng web demo.

Các artifact BPR cũ không đưa vào so sánh vì dùng ánh xạ chỉ số riêng, âm ngẫu nhiên và tập đánh giá 50.000 user; một lần thử trên Kaggle với `Adam` dày bị undertrain nên cũng loại, không trích số liệu.

## 5.4 Thảo luận

### 5.4.1 So sánh với tài liệu

Không đặt số tuyệt đối cạnh số báo cáo khác vì dữ liệu, lọc, chia và giao thức đều khác [15]. Xu hướng thì so sánh được: Kang và McAuley [12] báo cáo SASRec vượt CF trên sampled 1+100; ở dữ liệu này SASRec chỉ vượt ALS ở HR, không vượt ở NDCG — kết luận đó đúng một phần. Việc tầng học kết hợp vượt trộn cố định phù hợp với hệ thống hai giai đoạn [6] và stacked generalization [22].

### 5.4.2 So sánh theo nhiều khía cạnh & chi phí vận hành thực tế

**Bảng 5.3:** So sánh các phương án theo độ chính xác, chi phí huấn luyện lại, thích ứng thay đổi và xử lý sản phẩm mới

| Tiêu chí | ALS | SASRec | BPR-MF | SBERT (`MiniLM`) | `Listwise MLP 2b` (demo) | **`Listwise MLP 3b + SBERT` (chốt)** |
|---|---|---|---|---|---|---|
| Nguồn tín hiệu | Ma trận tương tác | Trình tự (50 item) | Pairwise CF + bias | Văn bản nội dung | ALS + SASRec | **ALS + SASRec + SBERT** |
| Chi phí train / cập nhật | Nặng (CPU, toàn ma trận) | Rất nặng (GPU nhiều giờ) | Nặng (bảng emb. 3,3M×64) | **Rất nhẹ** (chỉ encode text mới) | Nhẹ (705 tham số) | **Rất nhẹ** (tầng trộn 1.025 tham số) |
| Thích ứng sở thích đổi nhanh | Kém (tĩnh) | **Tốt** (chuỗi mới nhất) | Kém (tĩnh) | **Tốt** (mean vector mới) | Trung bình–Tốt | **Tốt nhất** (SASRec + SBERT + retrain MLP) |
| Sản phẩm mới (item cold-start) | Không | Không | Không | **Có ngay** (ms) | Không | **Có ngay** (qua SBERT) |
| HR@10 / NDCG@10 test | `0,6887 / 0,5351` | `0,7070 / 0,4900` | `0,7444 / 0,5403` | `0,4987 / 0,3022` | `0,7661 / 0,5830` | **`0,8009 / 0,6122`** |

### 5.4.3 Lý do chọn `listwise_mlp_3b_sbert` làm mô hình tối ưu trên thực tế

Khi đặt trong bài toán thương mại điện tử có **sở thích khách hàng thay đổi liên tục** và **sản phẩm mới được thêm mỗi ngày**, **`listwise_mlp_3b_sbert` (`ALS + SASRec + SBERT`, 14 đặc trưng, 1.025 tham số)** là lựa chọn cân bằng nhất vì ba lý do:

1. **Vượt trội hơn bản 2 nhánh và bản `+BPR`:** đạt `HR@10 = 0,8009 / NDCG@10 = 0,6122`, vượt bản 2 nhánh **`+0,0352` HR@10 / `+0,0296` NDCG@10** và vượt bản `+BPR` **`+0,0180` HR@10 / `+0,0135` NDCG@10**. BPR-MF trùng vai trò lọc cộng tác tĩnh với ALS, tốn thêm chi phí duy trì một bảng embedding lớn mà **vẫn không giải quyết được item cold-start**.
2. **Đơn giản hơn `In-Block Gated Residual` nhưng cùng hiệu năng:** hai mô hình có cùng **`NDCG@10 = 0,6122`** và **`MRR = 0,5618`** (CI95 trùng nhau hoàn toàn: `[0,61166; 0,61268]` vs `[0,61166; 0,61269]`). `Listwise MLP` chỉ có **1.025 tham số** nên huấn luyện lại và suy luận nhanh hơn, dễ giải thích và dễ triển khai.
3. **Lịch cập nhật thực tế 3 tầng tiết kiệm chi phí:**
   - **Thời gian thực (ms):** sản phẩm mới được encode văn bản bằng `SBERT` để đưa ngay vào danh mục; tương tác mới được cập nhật vào chuỗi 50 item của `SASRec` và vector trung bình của `SBERT`.
   - **Định kỳ ngắn ngày / tuần (vài phút):** retrain tầng `Listwise MLP` (**1.025 tham số**) trên dữ liệu validation mới nhất để tự chỉnh lại trọng số khi hành vi dịch chuyển (*concept drift*).
   - **Định kỳ dài tháng (hàng giờ):** retrain lại `ALS` và `SASRec` để bổ sung embedding cho các sản phẩm mới đã tích lũy đủ tương tác.

> **Ranh giới minh bạch với Demo:** kết quả offline đề xuất chốt là **`listwise_mlp_3b_sbert`** (`0,8009 / 0,6122`). Ứng dụng web demo (`model_demo/listwise_mlp_10ep.pt`, mục 5.5) hiện vẫn chạy bản 2 nhánh (`0,7661 / 0,5830`) để minh họa luồng phục vụ trực tuyến và sẽ được nâng cấp khi tích hợp kho vector `SBERT` vào dịch vụ serving.

### 5.4.4 Giới hạn của giao thức cần nêu cùng số liệu

1+100 dùng negative ngẫu nhiên dễ hơn full-catalog; thứ tự mô hình có thể đổi ở full catalog hoặc khi negative theo độ phổ biến [15]. Ngoài ra: quy tắc hòa điểm chưa được đo riêng; val và test khác phân phối (ALS val NDCG@10 0,5917 so với test 0,5351) nhưng test chỉ chấm một lần nên không dùng để tune; mỗi baseline chỉ train một seed nên CI chỉ phản ánh chọn mẫu user; ~0,15% user test (3.538 ca) có đáp án mua lại trong history.


> Chi tiết Q&A phản biện và phụ lục (cấu hình, artifact, sự cố demo, danh mục bảng) xem `docs/results/BAO_CAO_DATN_CHI_TIET.md`.

## 5.5 Demo

### 5.5.1 Demo ngoại tuyến

Kịch bản `scripts/demo_clean_rerank.py` nạp `model_demo/listwise_mlp_10ep.pt` cùng mảng điểm sạch của ALS/SASRec, với mỗi user in thứ hạng của đáp án theo ba mô hình và số user có đáp án trong top-10. Cách đọc: nếu ALS xếp hạng 14, SASRec hạng 3 và listwise hạng 2 thì thấy rõ tầng kết hợp lấy thông tin từ cả hai. Chạy: `python scripts/demo_clean_rerank.py --n 10`.

### 5.5.2 Ứng dụng web hai tab

Backend FastAPI (`app/src/api/main.py`) và giao diện React (`app/frontend/src/App.tsx`) có hai tab:

- **Model Demo:** top-10 của ALS, SASRec và Listwise MLP 10ep trên cùng một user/ứng viên, có tô sáng hit.
- **Gợi ý:** nhập item ID cách nhau bằng dấu phẩy (≥ 5 item) → listwise real-time; < 5 item hoặc rỗng → most-popular. Click vào sản phẩm trong kết quả sẽ thêm item đó vào history và chấm lại.

Endpoint chính: `/health`, `/models`, `/metrics`, `/login`, `/users/sample`, `/recommend`, `/demo/clean`, `/docs`. Mô-đun `app/src/models/early_mlp_reranker.py` nạp state dict listwise và tính điểm; `app/src/serving/listwise_service.py` điều phối ALS pseudo-user + SASRec + MLP. Các mô tả cũ về "bốn tab: cửa hàng, bảng xếp hạng, trình mô phỏng, kiến trúc", endpoint `/interact` và nhận định "chưa tích hợp suy luận trực tuyến" đã không còn đúng với code hiện tại.

### 5.5.3 Demo online là xấp xỉ, không phải giao thức offline

Bảng 5.2 là số liệu offline trên ma trận 1+100 cố định. Demo online lấy pool ứng viên từ ALS dot-product, dùng trung bình embedding lịch sử làm vector user giả cho ALS, rồi SASRec + MLP xếp hạng lại. Vì vậy thứ hạng hiển thị minh họa luồng suy luận và phản ứng với lịch sử người dùng nhập, **không** dùng làm bằng chứng thay thế số liệu đánh giá.

### 5.5.4 Cài đặt và chạy

Hướng dẫn đầy đủ (Git LFS ~16 GB artifact, metadata 8,1 GB từ Hugging Face, Python 3.10+, RAM 8 GB, không cần GPU/Node vì frontend đã build sẵn) nằm ở `DEMO_REQUIREMENTS.md`. Lệnh chạy:

```bash
cd /home/clyde/DATN
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --app-dir app
# UI: http://localhost:8000  · Swagger: http://localhost:8000/docs
```

Thử API:

```bash
curl -X POST http://localhost:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"model":"listwise_mlp_10ep","k":10,"history":[0,1,2,3,4]}'
```

---

# CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 6.1 Kết luận

- **RQ1:** Bộ kết hợp học được cải thiện rõ so với từng mô hình riêng và trộn tĩnh. Trong nhóm 2 nhánh triển khai demo, Listwise MLP 10ep đạt HR@10 = 0,7661 / NDCG@10 = 0,5830, so với 0,7070/0,4900 (SASRec), 0,6887/0,5351 (ALS), 0,7222/0,5522 (z-score). Phần lớn mức tăng đến từ việc học kết hợp (Early MLP đã 0,5794 NDCG@10); dạng listwise 9 đặc trưng thêm +0,00354 [0,00345; 0,00363] và ngang LGBMRanker về HR@10. Khi mở rộng thêm nhánh BPR-MF (mục 6.3.6), cả hai họ reranker đều tăng mạnh dù mới fit 200.000 user val: `early_mlp_bpr_5ep` đạt 0,7811 / 0,5962 và `listwise_mlp_bpr_10ep` đạt **0,7829 / 0,5987** (paired Δ = +0,01610 NDCG@10 trên 200.000 user test). Điều này khẳng định nút thắt của bản 2 nhánh nằm ở sự đa dạng tín hiệu đầu vào, và mục tiêu xếp hạng listwise vẫn thắng nhất quán so với BCE pointwise trong cả hai cấu hình.
- **RQ2:** **CÓ — đóng góp rất mạnh sau khi sửa ánh xạ.** Phiên bản SBERT cũ (`nguynteo/meybert`) bị lỗi ánh xạ (`NDCG@10 ≈ 0,0503`). Sau khi dựng lại embedding `all-MiniLM-L6-v2` khớp 99,98% catalog (`930.488 / 930.677`, `nguynteo/mateea`), SBERT đơn lẻ đạt HR@10 = `0,4987` / NDCG@10 = `0,3022`, và cải thiện có ý nghĩa thống kê trên **cả 4 kiểu fusion**: Late RRF60 (`+0,00727`), Late z-score (`+0,01386`), Early BCE (`+0,03056`), Listwise MLP (`+0,02956` → **`0,8009 / 0,6122`**), và In-Block Gated Residual (`+0,02956` → **`0,8011 / 0,6122`**, `avg_gate_activation = 0,5408`). Mức cải thiện từ SBERT gần **gấp đôi** mức cải thiện từ BPR-MF (`+0,0157`), khẳng định giá trị của tín hiệu đa phương thức (nội dung + tương tác).
- **RQ3:** Kiểm tra rò rỉ phải đi từ input: cần đối chiếu lịch sử đầu vào, cấu hình train/chấm và quy tắc fit/score trước khi chấp nhận kết quả.

Mô hình cuối cùng đang đóng gói trong demo là bản 2 nhánh tại `model_demo/listwise_mlp_10ep.pt` với cấu hình `model_demo/model_config.json` (ALS implicit CPU aligned + SASRec 1 head). Demo web đã có suy luận trực tuyến cho mô hình này và fallback most-popular cho người dùng ít lịch sử. Bản mở rộng 3 nhánh (`listwise_mlp_bpr_10ep_200kval.pt`) được lưu tại `Kaggle/outputs/` và sẽ được chạy nốt bản `full val` trước khi nâng cấp demo.

## 6.2 Hạn chế

1. Giao thức 1+100 dễ hơn full-catalog; số tuyệt đối và có thể cả thứ tự mô hình đổi ở giao thức khác [15]. Mẫu âm mới lấy ngẫu nhiên, chưa thử theo độ phổ biến.
2. Quy tắc hòa điểm nghiêm ngặt chưa được đo riêng.
3. Val và test khác phân phối; tầng kết hợp học trên val có thể chưa tối ưu cho test (test chỉ chấm một lần nên không tune ngược).
4. Mỗi baseline huấn luyện một seed; CI95 chỉ phản ánh chọn mẫu user. Lần chạy lại Kaggle cho dao động 0,001–0,002, cùng bậc với chênh Early MLP/listwise.
5. ~0,15% user test có đáp án xuất hiện lại trong history.
6. Các mở rộng `+BPR` (`0,7829 / 0,5987`) và `+SBERT` (`0,8011 / 0,6122`) chưa ghép chung thành mô hình 4 nhánh (`ALS + SASRec + BPR + SBERT`) và chưa tích hợp vào `model_demo/`. Ngoài ra cần xác nhận danh sách cột của `meta_text.parquet` trong `nguynteo/mateea` để bảo đảm không chứa `reviewText` của tập test; dữ liệu chỉ hai lĩnh vực và mốc thời gian dừng ở 2018; cold-start user chưa được huấn luyện (demo dùng most-popular).
7. Demo online dùng ALS pseudo-user và pool xấp xỉ, chưa đo độ trễ/dung lượng ở quy mô sản xuất.

## 6.3 Hướng phát triển

1. Chạy xếp hạng toàn catalog trên mẫu ~50.000 user để kiểm tra thứ tự mô hình có giữ nguyên không; thử negative theo độ phổ biến.
2. Ghép cả 4 nhánh (`ALS + SASRec + BPR + SBERT`) trên cùng tập test sạch, chạy full-val rồi nâng cấp checkpoint trong `model_demo/`.
3. Thêm đặc trưng thời gian và giá; đo ảnh hưởng của quy tắc hòa điểm và lặp huấn luyện nhiều seed để CI phản ánh cả dao động train.
4. Tối ưu luồng serving hiện có (cache user vector/pool, đo p95 latency), giữ nguyên ranh giới giữa demo online và số liệu offline.
5. Mở rộng xử lý cold-start user có metadata thay vì chỉ most-popular.

---

# TÀI LIỆU THAM KHẢO

1. Burges, C. J. C. (2010). *From RankNet to LambdaRank to LambdaMART: An overview.* MSR-TR-2010-82.
2. Burke, R. (2002). *Hybrid recommender systems: Survey and experiments.* User Modeling and User-Adapted Interaction, 12(4), 331–370.
3. Cao, Z., Qin, T., Liu, T.-Y., Tsai, M.-F., & Li, H. (2007). *Learning to rank: From pairwise approach to listwise approach.* ICML, 129–136.
4. Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). *Wide & Deep learning for recommender systems.* Workshop on DLRS, 7–10.
5. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR, 758–759.
6. Covington, P., Adams, J., & Sargin, E. (2016). *Deep neural networks for YouTube recommendations.* RecSys, 191–198.
7. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
8. Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs).* arXiv:1606.08415.
9. Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016). *Session-based recommendations with recurrent neural networks.* ICLR.
10. Hu, Y., Koren, Y., & Volinsky, C. (2008). *Collaborative filtering for implicit feedback datasets.* ICDM, 263–272.
11. Järvelin, K., & Kekäläinen, J. (2002). *Cumulated gain-based evaluation of IR techniques.* ACM TOIS, 20(4), 422–446.
12. Kang, W.-C., & McAuley, J. (2018). *Self-attentive sequential recommendation.* ICDM, 197–206.
13. Ke, G., Meng, Q., Finley, T., et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS 30, 3146–3154.
14. Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix factorization techniques for recommender systems.* Computer, 42(8), 30–37.
15. Krichene, W., & Rendle, S. (2020). *On sampled metrics for item recommendation.* KDD, 1748–1757.
16. Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization.* ICLR.
17. Ni, J., Li, J., & McAuley, J. (2019). *Justifying recommendations using distantly-labeled reviews and fine-grained aspects.* EMNLP-IJCNLP, 188–197.
18. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence embeddings using Siamese BERT-networks.* EMNLP-IJCNLP, 3982–3992.
19. Sun, F., Liu, J., Wu, J., et al. (2019). *BERT4Rec: Sequential recommendation with bidirectional encoder representations from Transformer.* CIKM, 1441–1450.
20. Tang, J., & Wang, K. (2018). *Personalized top-N sequential recommendation via convolutional sequence embedding.* WSDM, 565–573.
21. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). *Attention is all you need.* NeurIPS 30, 5998–6008.
22. Wolpert, D. H. (1992). *Stacked generalization.* Neural Networks, 5(2), 241–259.
23. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian personalized ranking from implicit feedback.* UAI, 452–461.

---


---

> Phụ lục A-D đã chuyển sang `docs/results/BAO_CAO_DATN_CHI_TIET.md`.
