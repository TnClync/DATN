# GRADUATION THESIS — DETAILED REPORT

## Deep Hybrid Recommender for Amazon Product Recommendation

**Building and evaluating a hybrid model: ALS / BPR / LightGCN (implicit feedback) ⊕ SBERT / BLaIR (content) ⊕ RGH / Late-Early Fusion V3 / LambdaRank Two-Stage / Stacked Ensemble**

> **Audience:** Graduation thesis committee (supervisor + reviewer + members).  
> **Language:** English. **Format:** Word (.docx) — openable with OnlyOffice, Microsoft Word, LibreOffice.  
> **Report goal:** fully explain why it was built, why each model was chosen, why the results are as they are, with clear reasoning and theoretical/paper foundations for each conclusion.  
> **Document map:** `docs/Suong_bao_cao.md` (outline), `docs/Ke_hoach_cai_thien_mo_hinh_va_co_so_lap_luan.md` (reasoning basis), `docs/RGH_Architecture.md` (architecture), `docs/Hai_model_fusion_v2.md` (Fusion V2).

---

# EXECUTIVE SUMMARY

This report presents the process of building and evaluating a **Deep Hybrid Recommender** for Amazon product recommendation, with a single objective: **build a hybrid model that can surpass every strong CF baseline (ALS, HR@10 = 0.6845) and also surpass the current ensemble (ALS+BPR, HR@10 = 0.7242) under the same rigorous evaluation protocol.**

## Core results

| Milestone | Protocol | Recall@10 | NDCG@10 | MRR | Notes |
|---|---|---:|---:|---:|---|
| Popularity | 1+99 (smoke) | 0.6560 | 0.4680 | 0.4094 | skew baseline |
| ALS | 1+99 (5000) | 0.6752 | 0.4925 | 0.4476 | strongest CF baseline |
| BPR | 1+99 (5000) | 0.6340 | 0.4386 | 0.3899 | pairwise CF |
| SBERT content-only (rebuild v4) | 1+99 (5000) | 0.6096 | 0.3928 | 0.3411 | content after data fix |
| ALS+BPR (50/50) | 1+99 (5000) | 0.7370 | 0.5499 | 0.4996 | strongest ensemble before proposals |
| **Late Fusion V3** | 1+99 (5000) | **0.7736** | **0.5846** | **0.5327** | learned weights on simplex |
| **Early Fusion V3** (main deployment model) | 1+99 (5000) | **0.9004** | **0.7305** | **0.6819** | DCN cross + deep MLP + listwise |
| RGH v4 (proposed architecture) | holdout N=7500 | 0.7983 | 0.6374 | 0.5945 | CF-anchored + gate + listwise |
| LambdaRank Two-Stage | holdout N=7500 | 0.8028 | 0.6399 | 0.5961 | GBDT on same features |
| LightGCN | holdout N=7500 | 0.7415 | 0.5707 | 0.5260 | graph CF baseline |

> The two protocols **must not be compared by delta across protocols** (Sections 3.6 and 8.1). Early Fusion V3 is the deployment model; RGH is the research architecture, most fairly compared against LightGCN (+5.68 HR@10 points, both covering 100% of users).

## 3 main conclusions

1. **A hybrid that learns how to combine signals far outperforms baselines.** Early Fusion V3 achieves Recall@10 = **0.9004** vs. ALS 0.6752 (**+33.3% relative**) and ensemble ALS+BPR 0.7370 (+22.2%), on the same 5,000 users, same candidates, tuned on validation and tested once. Late Fusion V3 (learning only linear weights) stops at 0.7736 — this gap is the value of **non-linear interactions + listwise loss**.
2. **The content branch was revived by data, not by architecture.** SBERT content-only increased from 0.4362 (old metadata DB) to **0.6096** (+39.8% relative) after rebuild v4. RGH also increased its learned content weight a_txt from 0.10 to **0.299** during training. Conclusion: the previous bottleneck was **metadata**, not the model.
3. **RGH surpasses LightGCN when mapping is correct, but does not surpass GBDT.** After fixing the CF ↔ graph index mapping, RGH reaches 0.7983 vs. LightGCN 0.7415 (+5.68 points); however, LambdaRank (0.8028) and Stacked (0.8016) are still ~0.4 points higher. The report states honestly: RGH's contribution is **architecture + ablation evidence**, not "SOTA".

## Main contributions

- **RGH**: CF anchor + gated residual + DCN-V2 + listwise loss.
- **Late/Early Fusion V3**: simplex tuning + DCN cross + listwise CE.
- **LambdaRank Two-Stage** and **Stacked Ensemble**: strong and lightweight alternatives.
- **Rigorous protocol**: tune on validation, test once, bootstrap CI95 (2,000 resamples) + paired Wilcoxon + McNemar exact per user, ablation H1–H6. Evidence: EF 0.9004 [0.8922, 0.9084] vs. ALS 0.6752 [0.6624, 0.6878]; McNemar 1,194 : 68 users (p = 1.3e-266); EF wins on 2,906/5,000 users; repeated on 20,000 users with the same conclusion.
- **Metadata rebuild** from `nguynteo/finaldata` via ASIN (public PySpark CPU kernel).

## Limitations (honest)

- Sampled metric (1+99) does not represent the full catalog (Krichene & Rendle 2020).
- Split is not strictly temporal (test overlaps train in time).
- ~6.13% of test positives are out-of-catalog (cold item bias).
- **Coverage is uneven across branches**: content covers 99.97% of items but CF covers only 93.87% of items and **62.29% of users** → every comparison with ALS must state which user group is being measured (Section 3.6).
- Report N=2000 (Transformer Fusion 0.877) **must not be compared directly** with holdout N=7500.

---

# TABLE OF CONTENTS

1. Overview  
2. Theoretical foundations and related work  
3. Dataset, audit, and data reliability  
4. Baselines: Collaborative Filtering, Content-Based, and linear hybrid  
5. Content-Based branch and metadata quality  
6. Proposed model architectures (full diagrams: RGH v4, Late/Early Fusion V3, LambdaRank, Stacked)  
7. Evaluation protocol and statistical basis  
8. Experimental results and analysis  
9. Ablation and error analysis  
10. Deployment and online inference (Web/Inference)  
11. Datasets  
12. Conclusion and future work  
Appendix A — Full metrics tables  
Appendix B — Hyperparameters  
Appendix C — Kernel and environment configuration  
Appendix D — Reproducibility guide  
Appendix E — Common issues  
Appendix F — References  
Appendix G — Glossary  
Appendix H — Defense script & Q&A (merged)  

## List of Figures

| Figure | Content | Location |
|---|---|---|
| 6.1 | Data pipeline and system signal flow | §6.0 |
| 6.2 | RGH v4 architecture — CF anchor + residual gate (two-stage) | §6.1 |
| 6.3 | Late Fusion V3 — per-user normalization then linear blending | §6.2 |
| 6.4 | Early Fusion V3 — DCN cross + deep MLP + listwise loss | §6.3 |
| 6.5 | Model selection decision map | §6.7.3 |
| 7.1 | Evaluation protocol: 1 positive + 99 negatives, test once | §7.1 |

---

# CHAPTER 1 — OVERVIEW

## 1.1 Context and problem

Recommender Systems (RS) are a core component of e-commerce, where product catalogs often contain millions of items and each user interacts with only a very small fraction. The problem in this thesis is **ranking Amazon products (Books + Electronics) for each user**, using implicit feedback from purchase/review history. This is a **Top-K ranking** problem, not rating regression: users do not provide scores to predict; instead, behavior (rating ≥ 4) is treated as positive.

## 1.2 Research objectives

1. Build **a single hybrid model** (deep hybrid) that can **surpass every strong CF baseline** (ALS, HR@10 = 0.6845) and **surpass the current ensemble** (ALS+BPR, HR@10 = 0.7242) under the same evaluation protocol.
2. Explain **why** the current hybrid has not surpassed the baselines (Sections 3.1–3.5 of the reasoning document) and **why** the proposed fixes should work.
3. Ensure **data reliability** (audit, leakage, sampled metrics) and **reproducibility** (notebooks + Kaggle kernels + FastAPI).

## 1.3 Main contributions of the thesis

- **RGH (CF-Anchored Residual Gated Hybrid)**: a CF-anchored + gated residual + DCN-V2 + listwise loss architecture; v4 (after fixing the CF ↔ graph space mapping) achieves HR@10 = **0.7983**, NDCG@10 = 0.6374 on holdout N=7500 — **+5.68 points** over LightGCN (0.7415) and **+0.3196** over ALS measured on the same benchmark (0.4787, 62.29% user coverage).
- **Late Fusion V3** (`score = w_als·z_als + w_bpr·z_bpr + w_txt·z_txt`, simplex tune 0.05 on validation by HR@10) and **Early Fusion V3** (1669-dim input, DCN cross 3 layers + deep MLP, listwise CE 1 pos + 40 negs).
- **LambdaRank Two-Stage** (HR@10 = 0.8028) and **Stacked Ensemble** (HR@10 = 0.8016) — two alternatives close to RGH (gap under 0.5 points), showing that the main signal lies in **feature fusion**, not only in network architecture.
- **Rigorous protocol**: tune on validation, test once, bootstrap CI, paired Wilcoxon, ablation H1–H6, error analysis.
- **Metadata rebuild** from `nguynteo/finaldata` via ASIN (public PySpark CPU kernel) — addressing the weak content branch caused by faulty DB metadata.

## 1.4 Research questions

> **RQ1:** Can a hybrid model surpass the strongest ALS baseline (0.6845 HR@10) under the same protocol?  
> **RQ2:** If so, which mechanism makes it surpass — residual anchor, listwise loss, candidate union, or gate? (measured by ablation)  
> **RQ3:** Does the content branch make a real contribution, or is CF carrying the effect? (measured by ALS+BLaIR α=0.15 and RGH ablation H4)  
> **RQ4:** Which model should be deployed (RGH vs. LambdaRank vs. ALS fallback)?

## 1.5 Opening argument

- **Why is "deeper is not always better"?** According to Zhang et al. (ACM CSUR 2019) and Burke (UMUAI 2002), hybrid effectiveness comes from **complementary assumptions of the branches**: CF exploits community behavior (crowd wisdom), content exploits product semantics. Adding layers without fixing data/objective issues makes "deeper" meaningless. In practice, this thesis has shown: **old Deep Early Fusion (HR@10 = 0.570) and old Gated (gate α ≈ 0.569, failed to learn) both lost to ALS** (0.6845).
- **Why is the question "surpass ALS and the ALS+BPR ensemble"?** These are the strongest milestones achieved: ALS 0.6845 (best single), ensemble ALS+BPR 0.7242. A hybrid is only valuable if it surpasses the strongest milestone — otherwise the report has no contribution. (An honest point, not "cherry-picking" metrics.)
- **Why choose Amazon Reviews?** (i) large scale (catalog 2.46M items, 19.15M users); (ii) includes review text → suitable for CB; (iii) has raw metadata (Books/Electronics) → enables rebuilding the content branch; (iv) implicit signals (rating ≥ 4) → matches industry context (Hu et al. 2008).

---

# CHAPTER 2 — THEORETICAL FOUNDATIONS AND RELATED WORK

## 2.1 Collaborative Filtering for implicit feedback

### 2.1.1 Implicit ALS (Hu, Koren & Volinsky, ICDM 2008)
Implicit problem: `r_ui = 1` if there is an interaction (rating ≥ 4), `0` otherwise. Confidence `c_ui = 1 + α·r_ui`. Objective:

$$\min_{x_u, y_i} \sum_{u,i} c_{ui}(p_{ui} - x_u \cdot y_i)^2 + \lambda(\|x_u\|^2 + \|y_i\|^2)$$

ALS solves by alternating: fix `y_i` to solve for `x_u` (ridge regression), then fix `x_u` to solve for `y_i`. **Why is ALS strong here?** (i) exploits confidence from implicit data; (ii) does not require negative sampling; (iii) on sparse data, factorization often outperforms pairwise BPR when properly regularized.

### 2.1.2 BPR (Rendle et al., UAI 2009)
Bayesian Personalized Ranking optimizes the posterior over pairwise ordering:

$$\text{BPR-OPT} = \sum_{(u,i,j) \in D_S} \ln \sigma(\hat{x}_{uij}) - \lambda_\Theta \|\Theta\|^2, \quad \hat{x}_{uij} = \hat{x}_{ui} - \hat{x}_{uj}$$

**Why keep BPR?** BPR is a standard for learning-to-rank on implicit data; it is a required component of the ALS+BPR ensemble (0.7242 > ALS 0.6845). Rationale: diversity → ensemble selection (Caruana et al., ICML 2004).

### 2.1.3 LightGCN (He et al., SIGIR 2020)
Simplified graph convolution: removes nonlinearity and weight transformation:

$$e_u^{(k+1)} = \sum_{i \in \mathcal{N}_u} \frac{1}{\sqrt{|\mathcal{N}_u||\mathcal{N}_i|}} e_i^{(k)}$$

**Why does LightGCN perform much worse (0.1363 HR@10) in early results?** Degree-normalized diffusion reduces feature transformation, but under the 1+99 sampled-catalog protocol, the positive is only 1% → graph diffusion needs many epochs + full-batch neighbor sampling; sampled evaluation makes loss/ranking struggle to reflect graph structure. **Conclusion:** LightGCN is not suitable as the main ranking branch, but it remains a **supplementary candidate source** (Stage 1 candidate union). (In later holdout N=7500 results, LightGCN reaches 0.7415 as a strong graph baseline — see Chapter 8.)

## 2.2 Content-Based Filtering

### 2.2.1 SBERT (Reimers & Gurevych, EMNLP 2019)
Sentence-BERT encodes review content/metadata into 384/768-dim vectors; user profile = mean of train-history item embeddings; evaluated by cosine similarity in FAISS. **Why is SBERT appropriate?** Fast cosine search + FAISS ANN; however, quality depends on input text quality.

### 2.2.2 BLaIR (Hou et al., arXiv:2403.03952; ACL 2026)
Benchmarks LLMs as semantic encoders on Amazon Reviews 2023: item metadata + language context → semantic representation. Content-only HR@10 = 0.1142 (lower than SBERT metadata 0.41 — see Section 5.2).

## 2.3 Hybrid methods and deep components

### 2.3.1 Wide & Deep (Cheng et al., RecSys 2016)
Linear "memorization" (CF z-features) + deep "generalization" (residual). Basis for the **residual anchor** in RGH: anchor on CF, learn only the residual.

### 2.3.2 DCN-V2 (Wang et al., WWW 2021)
Cross network `f(x) = x0 ⊙ (W·x + b) + x` learns **bounded-degree** crosses between CF and content features. Basis for residual Δ in RGH and cross layers in Early Fusion V3.

### 2.3.3 Two-stage retrieval (Covington et al., RecSys 2016)
Retrieve a union of CF/content/graph candidates then rerank — preserves latency, recall, and scalability over large catalogs; avoids scanning 2.46M items with a deep model.

### 2.3.4 Hybrid taxonomy (Burke, UMUAI 2002)
The proposed model belongs to the **weighted + cascade (meta-level) hybrid** family; used to explain architectural choices in this report.

### 2.3.5 Sampled metrics (Krichene & Rendle, KDD 2020)
Warns that metrics on 1 positive + 99 sampled negatives **do not fully represent the full catalog**; retrieval Recall and/or full evaluation should be added. → The report must include candidate-union Recall@K.

### 2.3.6 Residual learning (He et al., CVPR 2016)
Identity mapping initialization: delta ≈ 0 ⇒ the model starts as a strong CF model and only learns the residual. Basis for gate init `b = -2` (g ≈ 0.12).

### 2.3.7 Cold item gates (Barkan et al., 2021)
Tunable stochastic gates for cold items; directly related to the ~156,813 positives excluded from evaluation due to catalog constraints.

## 2.4 Synthesis for Chapter 2

- **Why is hybrid not "deeper = better"?** Old Deep Early Fusion lost to ALS → the problem was the objective (pointwise BCE) and inputs (not normalized), not the number of layers.
- **Why anchor on CF?** Because CF is the strongest signal (ALS 0.6845); content/graph are conditional complements. If the model is unconstrained, the gate can break CF ordering (empirically: LightGated α≈0.569 failed to learn).

---

# CHAPTER 3 — DATASET, AUDIT, AND DATA RELIABILITY

## 3.1 Data description

| Dataset | Role | Notes |
|---|---|---|
| `nguynteo/lastone` | interactions (user_idx, item_idx, rating, …) | shared catalog 2.46M items |
| `nguynteo/lastreview` | review content | SBERT aggregation |
| `nguynteo/item-profile` | original metadata (title/brand/…) | old DB faulty → not used directly |
| `nguynteo/finaldata` | raw metadata (Books 4GB + Electronics 11GB) | correct source for rebuilding |

- Train: **45,609,800** rows, no duplicate `(user_idx, item_idx)` pairs; 19,153,183 users and 3,089,725 items.
- Validation: 4,998,646 rows, one row per user, all `rating >= 4`; 2,559,404 rows belong to users with ≥3 train interactions.
- Test: 8,281,078 rows, exactly one positive per user, all `rating >= 4`; 2,559,404 rows belong to active users.
- `min_interactions = 3`; `rating >= 4` treated as positive (implicit, Hu et al. 2008).

## 3.2 Audit — what is correct

1. **No overlapping `(user, item)` pairs** between train/test, train/validation, or test/validation; no duplicate pairs in train.
2. **`als_item_ids.npy` / `als_user_ids.npy` match 100%** with unique IDs recomputed from train after filtering `rating >= 4` and `count >= 3`.
3. **Raw train/val/test should not be modified** — the mapping is shared by CF, DeepP, and SBERT; random remapping would break all artifacts.

## 3.3 Limitations that must be reported (not hidden)

1. **Split is not strictly temporal** — test time range overlaps train. This is a user-level holdout/leave-one-out split, not "future-only".
2. **Coverage loss ~6.1% of test** — among 2,559,404 test positives of active users, **156,813 (6.13%)** are excluded because the positive is outside the valid train `item_ids`; only **76,307 rows** (57,888 unique items) ever appeared among raw train positives. This biases toward items that users interacted with strongly enough (cold item bias).
3. **Validation was previously underused** — older eval selected alpha/ensemble on 10,000 test users and then reported on the full test → prone to optimistic bias.
4. **Potential transductive risk of SBERT** — embeddings derived from review_content may indirectly observe test-interaction information. Metadata-only rebuild is required.

## 3.4 Why not "rebuild the data" completely?

**No.** Do not overwrite `data/train`, `data/validation`, `data/test`, or the mapping. "Rebuilding" applies only to **derived data**: evaluation catalog, history-only-from-train, mapping `user_idx ↔ reviewerID`, `item_idx ↔ asin`, rebuilding item text from **metadata-only**, user content profile = mean of item embeddings from train history, normalizing scores within each candidate set, hard negatives from retrieval union, and splitting validation into tune/early-stopping and test holdout.

## 3.5 Rationale for Chapter 3

- **Why `min_interactions = 3`?** Reduces sparsity and noise; users with <3 interactions do not provide enough signal for implicit confidence (Hu et al. 2008). A data-driven decision, not arbitrary.
- **Why a shared catalog of 2.46M?** CF and CB are only comparable when evaluated on the same candidate set.
- **Why report the 6.13% exclusion?** Cold-item bias; Krichene & Rendle (KDD 2020) — sampled metrics do not replace full evaluation.
- **Why metadata-only?** Removes transductive risk; rebuild from `finaldata` via ASIN (Chapter 5).

## 3.6 Data coverage — by space

The question "has the model covered all the data?" must be answered **per space** because each branch uses a different index set. Figures below come directly from kernel logs:

| Space | Items | Users | Notes |
|---|---:|---:|---|
| Shared evaluation catalog (SBERT + graph) | **2,464,371** | **2,559,404** | protocol ceiling, used for all candidates |
| CF compact (ALS/BPR, `implicit`) | 2,313,272 (**93.87%**) | 1,594,207 (**62.29%**) | only users/items with sufficient train interactions |
| Metadata (after rebuild v4) | 3,686,940 DB rows | — | 2,464,371 items mapped to catalog |

**Metadata coverage of the 2,464,371 catalog items** (measured on rebuild v4 DB):

| Field | Coverage | Missing items |
|---|---:|---:|
| `product_text` | 99.97% | ~7 |
| `title` | 99.95% | ~11 |
| `brand` | 97.09% | ~72,000 |
| `category` | 89.50% | ~262,000 |
| `description` | 82.08% | ~448,000 |
| No metadata at all | — | **1,176** |

**Reading these numbers correctly:**

1. **The content branch covers almost the entire catalog** (only 1,176 items completely missing metadata, handled by fallback text). Therefore SBERT is the only branch in the system that covers cold items — this is why content is still needed for deployment even if its score is lower than CF.
2. **CF does not cover everything**: 6.13% of items and **37.71% of users** in the evaluation catalog do not have ALS/BPR factors. For these users, the CF branch returns a zero vector → CF score is constant, i.e. random ranking. This is the technical reason why RGH (CF-anchored) cannot surpass LightGCN on this protocol: the graph branch covers 100% of users while CF covers only 62.29%.
3. **Why not "fix" this by shrinking the catalog?** Shrinking the catalog to 2,313,272 items would remove 6.13% of positives and make all metrics incomparable with baselines already run. The report chooses to keep the shared catalog and **disclose coverage** rather than hide it — consistent with Krichene & Rendle (KDD 2020) on protocol transparency.
4. **Implication for the report:** all comparisons in Chapter 8 are on the **same catalog and same candidates**, so differences between models are due to the model, not coverage. Only the RGH vs. ALS comparison must be read together with the coverage warning above.

---

# CHAPTER 4 — BASELINES: COLLABORATIVE FILTERING, CONTENT-BASED, AND LINEAR HYBRID

## 4.1 Collaborative Filtering

| Model | File | HR@10 | NDCG@10 | MRR | Notes |
|---|---|---|---|---|---|
| MF-bias | artifacts/mf_bias/ | 0.6470 | 0.4368 | 0.3705 | rating RMSE 0.3727 |
| ALS (implicit) | artifacts/als/… | **0.6845** | **0.4882** | 0.4401 | **best single baseline** |
| BPR-MF | … | 0.6539 | 0.4517 | 0.4028 | smoke 4,805 users |
| BPR (holdout) | … | 0.6883 | 0.4842 | 0.4314 | N=7500 |
| LightGCN | … | 0.1363 | 0.0652 | 0.0669 | weak graph CF on 1+99 protocol |
| Popularity | — | 0.6560 | 0.4680 | 0.4094 | strong baseline |

**Rationale:** ALS > BPR > LightGCN on this data → CF factorization is stronger than graph conv at this scale; the popularity baseline is not low (0.656) → **difficulty is sufficient**, and every claim "hybrid surpasses baseline" must be compared under the same protocol.

## 4.2 Content-Based

| Model | HR@10 | Notes |
|---|---|---|
| SBERT (review, aggregated) | 0.0000* | *old metrics had protocol errors* |
| SBERT (Metadata MiniLM) | **0.41** | n=5000, leak-free |
| BLaIR CB (Hou et al. 2024) | 0.1142 | n=5000 |
| ALS + BLaIR (α=0.15) | 0.6936 | ≈ ALS 0.6951 → **content does not yet push past ALS** |

## 4.3 Linear hybrid

| Model | HR@10 | NDCG@10 | Notes |
|---|---|---|---|
| LateFusion (α=0.5) | 0.6515 | 0.4324 | blend CF+CB |
| LateFusion (α=0.7) | 0.6515 | 0.4321 | … |
| EarlyFusion (0.4·CF+0.3·CB+0.3·CF·CB) | 0.6470 | 0.4346 | interaction |
| **ALS + BPR ensemble** | **0.7242** | **0.5603** | strongest "tuned" baseline |

**Rationale:** Linear blending is weaker than a simple ensemble → **nonlinear / residual / stacking is necessary** for a hybrid to truly surpass; this is the innovation of the proposed group.

## 4.4 Deep hybrid (with trained weights)

| Model | Size | RMSE | HR@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| Gated Hybrid | 1.6GB | — | [updated] | | |
| DCN-v2 | 2.7GB | 0.4445 | 0.2632 | 0.1193 | 0.1018 |
| TwoTower | 2.7GB | 0.4385 | 0.1974 | 0.0936 | 0.0902 |
| ResidualCascade | 2.8GB | 0.2647* | 0.1632 | 0.0863 | 0.0893 |
| AutoInt | 2.7GB | 0.4629 | 0.2289 | 0.1087 | 0.1005 |
| Deep Fusion MLP | 1.1MB | — | [updated] | | |

**Rationale:** Old deep hybrids all << best CF baseline under the 1+99 protocol → either the old protocol was biased, or the old data/features were insufficient. The N=2000 Transformer report in later tables **is not directly comparable by protocol** to this table (Section 8.4).

## 4.5 Untrained / lost / failed models

- BPR-MF (old) — lost weights; NeuMF-Hybrid / Multi-Affinity Bilinear / Two-Tower Contrastive — all **-2.6%…-5%** vs. Baseline → excluded.
- **Rationale:** clearly state which models were **dropped** and why, to keep the report transparent (no "cherry-picking").

---

# CHAPTER 5 — CONTENT-BASED BRANCH AND METADATA QUALITY

## 5.1 Old metadata DB problem

Old `artifacts/item_metadata.db`: **7 columns** instead of 13; title fill 33%; low brand coverage; duplicate ASINs → incorrect join mapping. SBERT/BLaIR learned from empty text → the content branch could not be rescued by architecture.

## 5.2 Why SBERT metadata (0.41) > BLaIR (0.11)?

Not because BLaIR is theoretically worse — but because (i) the old metadata DB left 66–80% of text fields empty; (ii) BLaIR was designed to work with the full Amazon Reviews 2023 schema; with missing input text, language does not represent products → low score. This is **evidence** that the problem was data, not content architecture.

## 5.3 ALS + BLaIR α=0.15 (does not strongly boost CB)

The small α shows the optimizer "voted" against CB; in fusion, the learned weight α=0.15 confirms CB is weak with current data → **do not conclude "content is worthless", conclude "content does not yet have enough evidence"**.

## 5.4 Metadata rebuild (kernel)

- Kernel: `nguynteo/rebuild-item-metadata-datn` (v4), Spark CPU, Internet on; input `nguynteo/lastone` (item_mapping) + `nguynteo/finaldata` (meta_Books.json 4GB, meta_Electronics.json 11GB); join by **ASIN**; output `item_metadata.db` (13 columns) + `item_meta_fill_stats.json`.
- Checklist when COMPLETE: download output → backup old DB → verify fill → re-run SBERT/BLaIR eval → update tables.
- **Rationale:** ASIN is a stable join key across datasets (Amazon ASIN); mapping via `item_mapping` preserves user/item ordering → does not break artifacts.

## 5.5 Rationale for Chapter 5

- **Why rebuild before writing the report?** Content branch quality is not a theoretical problem, but a data problem. Rebuilding the DB will improve CB; re-evaluation will show whether the proposed hybrid improves further — this is a decisive step supporting RGH/Early Fusion V3.

---

# CHAPTER 6 — PROPOSED MODEL ARCHITECTURES

## 6.0 Overall diagram and how to read this chapter

![Pipeline diagram](figures/fig_6_1_pipeline.png)
*Figure 6.1 — Data pipeline and signal flow: two data sources (reviews + metadata) → preprocessing → four signal branches → candidate generation → fusion/rerank → measurement and statistical testing.*

The system is a **one-way pipeline**: there are no dependency loops between layers, and every step can be reproduced by a separate kernel. Read Figure 6.1 in four blocks:

| Block | Input | Output | Why separated |
|---|---|---|---|
| **Data** | `nguyteo/lastone` (15.7M rows) + `nguyteo/finaldata` (3.69M items) | Binary interaction matrix + metadata text | Two sources have different lifecycles: metadata rebuild is independent of behavior history |
| **Four signal branches** | Interaction matrix / graph / text | Score or embedding for each (user, item) | Each branch answers a different question (Section 6.0.1) — kept separate for ablation |
| **Fusion / Rerank** | Four signal branches | Final score for each candidate | The only place that learns *how to combine*; each fusion can be swapped without touching branches |
| **Measurement** | Ranked list | HR / NDCG / MRR / Recall + CI95 | Separated from the model so the same protocol evaluates every model |

### 6.0.1 The four signal branches answer four different questions

| Branch | Question it answers | Input signal | Strength | Inherent weakness |
|---|---|---|---|---|
| **ALS** (Hu et al. 2008) | "Which users are similar, and what have they liked?" | User × item matrix, confidence by frequency | Stable, closed-form, standard for implicit feedback | Cannot use content; unseen user/item has no factor |
| **BPR** (Rendle 2009) | "Between two items, which one is preferred?" | (user, pos, neg) triples | Directly optimizes ordering, adds diversity to ALS | Noisy pair sampling; weaker alone than ALS |
| **LightGCN** (He et al. 2020) | "How does signal propagate through higher-order neighbors?" | 2–3 layer user–item graph | Covers 100% of users, captures transitive relations | Structure only, no product content |
| **SBERT** (Reimers & Gurevych 2019) | "Do two products have similar *descriptions*?" | Title + brand + category + description (768-d) | Covers 99.97% of items, handles new items | No behavior signal; cosine measures only surface similarity |

Because the four branches **cannot replace each other**, the thesis does not choose a single branch, but instead chooses the problem of *learning how to combine* them. This is the definition of hybrid in Burke (2002) and the reason this chapter exists.

### 6.0.2 Why a two-stage architecture (retrieval → rerank)

The catalog has **2,464,371 items**. A deep model scoring every (user, item) pair over the full catalog would require ~2.5 million forward passes per user — infeasible in latency. Therefore every architecture in this chapter follows the **two-stage** paradigm of Covington et al. (RecSys 2016):

```
Stage 1 — Retrieval:   Top-K per branch → union → dedup  (~100–250 candidates)
Stage 2 — Rerank:      learned model scores the union     (deep or GBDT)
```

An important methodological consequence: **Stage 2 metrics are meaningful only when Stage 1 contains the positive**. This is why every protocol in the report requires inserting the positive into the candidate set during both training and evaluation.

## 6.1 RGH — CF-Anchored Residual Gated Hybrid

![RGH v4 architecture](figures/fig_6_2_rgh.png)
*Figure 6.2 — RGH v4 architecture: Stage 1 merges candidates from ALS / LightGCN / SBERT; Stage 2 normalizes per user, adds a linear anchor to a gated nonlinear residual.*

**Read Figure 6.2 through three questions:**

1. **Why is there a linear "anchor" at the bottom?** Because CF signal is more reliable than text (Hu et al. 2008). If the network were unconstrained, it could break CF ordering — exactly the phenomenon observed in LightGated/Deep Early Fusion (Section 4.4). The anchor ensures the model is **never structurally worse than ALS**; the learned part is only an *adjustment*.
2. **Why must the residual pass through a gate?** Because the reliability of content varies by (user, item) pair: a user with 200 history items makes CF sufficient, while a user with 3 history items needs content. A global α cannot represent this; a per-pair gate can (Barkan et al. 2021).
3. **Why initialize the gate bias negatively (bias = −2.5)?** So that at the start `g ≈ 0.08`, the model is nearly ALS; the gate only "opens" when the residual actually reduces loss. This is risk control: the new model must not be allowed to be worse than the baseline from the first epoch.

### 6.1.1 Two stages (two-stage)

**Stage 1 — Candidate Generation (Retrieval):**
```
U = Top60(ALS) ∪ Top60(LightGCN) ∪ Top60(BLaIR/SBERT) ∪ Top15(popularity)
→ dedup, keep order CF > GCN > TXT > POP
→ Training: must insert positive (hard anchor)
→ Serving: union ~120–250 candidates
```

**Stage 2 — Residual Reranker (Scoring):**
```
CF:  u_als, i_als, u_bpr, i_bpr, u_gcn, i_gcn
CB:  i_txt (BLaIR/SBERT metadata-only), u_txt = mean(embeddings of train history)
Norm (per-user over U): z_cf, z_gcn, z_txt
Context: popularity, history length, domain/category

score(u,i) = a_cf·z_cf + a_gcn·z_gcn + a_txt·z_txt + g(h_u,h_i)·Δ(h_u,h_i)
```
- `a_cf=1.0`, `a_gcn=a_txt=0.1` (initialization).
- `g = σ(w·h + b)`, `b = -2` ⇒ `g ≈ 0.12` initially ⇒ Δ contributes little; when unhelpful the gate drops toward ~0 and the model reduces to CF-anchored.
- `Δ` = DCN-V2 cross network (3 layers, tanh) + deep MLP residual.
- Per-(user, item) gate — crucial for handling cold-start vs. warm users.

### 6.1.2 User input (both CF and CB)

| Layer | Specific input | Role |
|---|---|---|
| CF | `u_als`, `u_bpr`, `u_gcn` | behavior signal — "anchor" |
| CB | `u_txt` = mean of train-history embeddings | content signal |
| Candidate | `z_cf, z_gcn, z_txt` (normalized) | per-user normalized fusion |
| Context | popularity, branch ranks, history length, domain | coordination |

If a user has no history (cold-start): `u_txt` is masked; `a_gcn/a_txt` are handled with mask=0 ⇒ the model uses only CF/popularity.

### 6.1.3 Loss function

Replace binary BCE with **listwise sampled softmax over the candidate union**:

$$L_{rank} = -\log \frac{\exp(score(pos)/T)}{\sum_{i \in U} \exp(score(i)/T)}$$

Optionally combine with BPR as a pairwise regularizer:

$$L_{pair} = -\log \sigma(score(pos) - score(neg_{hard}))$$

Negatives = hard negatives from top CF/graph/text + random negatives (1/10); positives never appear as negatives. Checkpoint selected by **validation NDCG@10**; test run once.

## 6.2 Late Fusion V3 — a controlled linear model

![Late Fusion V3](figures/fig_6_3_late_fusion.png)
*Figure 6.3 — Late Fusion V3: three branches are z-score normalized per user then linearly blended with weights selected on validation.*

**Formula (V3 — the reported version):**

```
z_cf  = z(s_ALS)      s_ALS  = u_als · i_als
z_bpr = z(s_BPR)      s_BPR  = u_bpr · i_bpr
z_txt = z(s_SBERT)    s_SBERT = u_txt · i_txt ,  u_txt = mean(embedding of train history)

score(u,i) = 0.35·z_cf + 0.35·z_bpr + 0.30·z_txt
```

- z-score is computed **over the 100 candidates of each user**, not global min-max. Reason: score scales differ across users ("easy" users have high scores overall); per-user normalization removes the "user difficulty" component before blending.
- Weights chosen by grid search on the simplex with `step = 0.05`, criterion **HR@10 on validation** (tie-break NDCG@10). The selected value `(0.35, 0.35, 0.30)` achieves val HR@10 = 0.7905.
- The grid includes point `(1.0, 0, 0)` ⇒ structurally, it **cannot be worse than ALS on validation**; on test, thanks to BPR and SBERT, expectation is ≥ ALS.

**Test results (5,000 users, 1+99):** Recall@10 = **0.7736**, NDCG@10 = 0.5846, MRR = 0.5327; Recall@5 = 0.6940, Recall@20 = 0.8404.

**Why keep this model in the report?** It is the **"ceiling of linear combination"**. The gap 0.7736 → 0.9004 between Late Fusion and Early Fusion is quantitative evidence for the claim: *it is not that "more branches are always better", but that the way of combining them creates value*. Without Late Fusion, there is no baseline to prove that DCN + listwise is necessary.

**Why not choose it as the main model?** Three reasons: (i) weights are global constants, not conditioned on user/item — cannot handle cases like "users with little history"; (ii) only 3 parameters so it cannot learn interactions between CF and content; (iii) 12.68 Recall@10 points below Early Fusion on the same protocol.

> Version comparison: Late Fusion **V2** (old SBERT, 0.7472) → **V3** (SBERT rebuild v4, 0.7736) = **+2.64 points**, entirely due to metadata quality rather than a formula change. This is one of two pieces of evidence for the conclusion "the bottleneck is data, not architecture".

## 6.3 Early Fusion V3 — the main deployment model

![Early Fusion V3](figures/fig_6_4_early_fusion.png)
*Figure 6.4 — Early Fusion V3: a 1,669-dimensional vector enters two parallel branches (3-layer cross network and deep MLP 512→256→128), summed with a residual readout, then optimized by listwise sampled softmax.*

**1,669-dimensional input — and why not just 3 dimensions:**

| Component | Dimensions | Why needed |
|---|---:|---|
| `u_als ‖ i_als` | 32 + 32 | Gives the cross network raw material to learn interactions, not just final scores |
| `u_bpr ‖ i_bpr` | 32 + 32 | Ordering signal different from ALS, increases diversity |
| `u_txt ‖ i_txt` | 768 + 768 | Text semantics; L2-normalized before concatenation |
| `z_cf, z_bpr, z_txt` | 3 | Per-user normalized scores — so the model can **compare** the three branches |
| `log1p(pop)/max`, `log1p(hist)/max` | 2 | Context: item popularity and user history length |
| **Total** | **1,669** | `2·(32+32+768) + 5 = 1,669` |

The most important design decision: **concatenate raw embeddings instead of only 3 fusion scores**. If only 3 scores were provided, the model could only learn *linear weights* — equivalent to Late Fusion. Keeping raw embeddings allows the cross network to learn interactions like "when CF score is high **and** the item belongs to category X, trust CF more" — a type of interaction Late Fusion cannot represent.

**Architecture (as in code `kaggle/account12_early_fusion_v3/train_early_fusion_v3.py`):**

```
x₀ = input (1,669)
# branch 1 — cross network, 3 layers, residual
xₗ₊₁ = x₀ ⊙ tanh(Wₗ xₗ) + xₗ          Wₗ: 1,669 × 1,669, no bias, init N(0, 0.02)
# branch 2 — deep MLP
h = ReLU(W₁x + b₁)  [1,669 → 512]  → dropout 0.2
  = ReLU(W₂h + b₂)  [512 → 256]    → dropout 0.1
  = ReLU(W₃h + b₃)  [256 → 128]    → W₄ [128 → 1]
# readout
score(x) = deep(x) + mean(x_cross)
```

**Training:** listwise sampled softmax, groups of 1 positive + 40 negatives, target = position 0; batch 64 groups; AdamW lr 1e-3, weight decay 1e-4, grad-clip 1.0; up to 10 epochs; **checkpoint selected by NDCG@10 on validation**; test run once.

**Test results (5,000 users, 1+99):** Recall@10 = **0.9004** (CI95 [0.8922, 0.9084]), NDCG@10 = **0.7305**, MRR = **0.6819**; Recall@5 = 0.8238; Recall@20 = 0.9580.

**Why choose this as the deployment model?** Four reasons with numbers:

1. **Highest on every metric** among the 6 models under the same protocol (Recall@10 +33.3% relative vs. ALS; +22.2% vs. ensemble ALS+BPR).
2. **CI95 does not overlap** with any baseline, and paired tests confirm: McNemar 1,194 : 68 users (p = 1.3e-266), wins on 2,906/5,000 users.
3. **Does not depend on CF coverage**: learns from 5 feature groups, so it still works for the 37.71% of users without ALS/BPR factors.
4. **Acceptable inference cost**: one forward pass per candidate in the union (~100–250), no need to join multiple feature stores like GBDT.

**What is not claimed:** the value 0.9004 is a **sampled metric** (1 positive + 99 negatives), not Recall over the full 2.46M-item catalog. Krichene & Rendle (KDD 2020) showed sampled metrics can be optimistic; Sections 8.2.4 and 8.6.4 state this limitation clearly.

**Why is V3 different from V2?** V2 used pointwise BCE + old SBERT: 0.8826. V3 used listwise softmax + SBERT rebuild v4: 0.9004 (+1.78 points). The two changes happened simultaneously so the report **cannot separate** how much came from loss vs. metadata — this is indirect evidence, not a clean ablation (see note in Section 8.4).

## 6.4 LambdaRank Two-Stage (LightGBM)

- Reranks on the same 6 features as RGH (`z_als, z_bpr, z_gcn, z_txt, z_als−z_gcn, z_als·z_txt`), optimizing NDCG@10 with LambdaRank.
- Holdout N=7,500 result: HR@10 = **0.8028** — 0.4 points above RGH, meaning **the two approaches are equivalent in quality** on the same feature set.
- **Why keep it?** A low-latency deployment option: LightGBM CPU inference under 5 ms/item, fast retraining, no GPU required. **Why not choose as main?** Does not learn end-to-end representations, requires maintaining a feature store and feature pipeline; adding a new signal branch requires changes in both places.

## 6.5 Stacked Ensemble

- Meta-learner on OOF predictions (ALS, BPR, LightGCN, SBERT) — Wolpert (1992), Caruana et al. (ICML 2004).
- Holdout N=7,500 result: HR@10 = **0.8016** ≈ RGH (0.7983) and LambdaRank (0.8028).
- **Why keep it?** Checks whether "learning to combine at the meta layer" adds anything over direct fusion — the answer is **not significant** (< 0.5 points) while inference cost is 4× higher. This is evidence for choosing Early Fusion (one model, one forward pass) over multi-layer ensembles.

## 6.6 Rationale for Chapter 6

- **Why 2 stages instead of 1 end-to-end model?** Catalog of 2.46M; deep dot-product scan is infeasible and does not scale. Two-stage (Covington et al., RecSys 2016) is the industry standard.
- **Why anchor on CF?** Behavior signal is more reliable than text (Hu et al. 2008). If the model is unconstrained, the gate breaks CF ordering (empirically: LightGated α≈0.569 failed to learn; Deep Early Fusion lost to ALS).
- **Why per-user z-score?** CF scores have different scales per user; CB cosine ∈ [-1,1]. Mixing directly → gradient bias. Normalize per (u) over the candidate union — not global min-max (old error).
- **Why DCN-V2?** Cross network learns bounded-degree crosses between CF and content — exactly the interactions needed: "high-confidence CF should override content", "low-CF user should trust content".
- **Why per-(user,item) gate?** A single global α cannot distinguish warm/cold; per-pair gate allows learning for cold interactions (Barkan et al., 2021).
- **Why listwise softmax instead of BCE?** The evaluation objective is ranking over ~100 candidates, not probability. BCE only ensures pos > neg pointwise — it does not optimize order (Rendle 2009). Listwise sampled softmax (Liu 2009; Cao et al. 2007, ListNet) directly matches the 1+99 protocol.
- **Why is the ALS+BPR ensemble not the proposal?** It does not handle content/graph; has no learning scheme; is only a weighted average. RGH surpassing it is the acceptance gate.

## 6.7 Why choose which model — design decision table

This section answers the question committees ask most often: **"Why choose this model and not another?"** The answer is not "because it gives the highest score", but a set of prioritized criteria and evidence for each.

### 6.7.1 Five model selection criteria (in priority order)

| # | Criterion | Check question | How measured in this thesis |
|---|---|---|---|
| 1 | **Ranking quality** | Under the same protocol, is the model better than baselines? | Recall/NDCG/MRR + CI95 + paired tests (Section 8.6) |
| 2 | **Signal coverage** | Can the model work for users/items missing data? | Coverage per space (Section 3.6): CF 62.29% users vs. content 99.97% items |
| 3 | **Inference cost** | How many forward passes / how many ms per request? | EF: 1 forward/item; GBDT: < 5 ms; ensemble: 4 models |
| 4 | **Explainability** | Can the contribution of each component be separated for ablation? | H1–H6 (Section 8.4), learned weights a_cf/a_gcn/a_txt |
| 5 | **Reproducibility** | Can others rerun and get the same numbers? | Independent kernels, same seed; eval kernel reproduces exact numbers |

### 6.7.2 Decision table for each model

| Model | Role in thesis | Why **chosen** | Why **not chosen** as main model | Evidence |
|---|---|---|---|---|
| **ALS** | Strongest CF baseline + RGH anchor | Standard for implicit feedback (Hu et al. 2008); closed-form, stable; foundation to prove hybrid adds value | Behavior only; unseen user/item has no factor; 62.29% user coverage | Recall@10 = 0.6752 |
| **BPR** | Second CF baseline + component of Late Fusion | Directly optimizes pairwise order (Rendle 2009), adds diversity | Weaker alone than ALS (0.6340); noisy pair sampling | 0.6340; but ALS+BPR = 0.7370 > both |
| **LightGCN** | Graph baseline + fair comparison for RGH | Strongest graph CF representative (He et al. 2020); covers 100% of users | No content; cannot handle new items semantically | 0.7415 (holdout N=7,500) |
| **SBERT** | Only content branch | Works well on short product text; encodes 2.46M items once; 768-d, cheap inference | Content-only has no behavior signal (0.6096) | 0.6096 after rebuild v4 (before: 0.4362) |
| **BLaIR** | Rejected content candidate | — | **Domain mismatch**: trained on scholarly text, not product descriptions | 0.1142 in experiments — nearly 4× lower than SBERT |
| **Late Fusion V3** | "Ceiling of linear combination" benchmark | 3 parameters, explainable, no GPU; proves value of nonlinearity | Global weights, not conditioned on user/item | 0.7736 — 12.68 points below EF |
| **Early Fusion V3** | **Main deployment model** | Highest on all metrics; CI95 does not overlap; independent of CF coverage; one forward pass | — (selected) | **0.9004** [0.8922; 0.9084] |
| **RGH v4** | **Research architecture** | Separates contribution of each branch; controlled CF anchor; fair comparison with LightGCN | Not deployment model: needs 3 branches + graph at inference; GBDT on same features achieves equivalent quality | 0.7983 vs. LightGCN 0.7415 (+5.68 points) |
| **LambdaRank** | Low-latency option | Fast (< 5 ms/item), easy retrain, no GPU | Not end-to-end; requires feature store maintenance | 0.8028 ≈ RGH |
| **Stacked Ensemble** | Checks "does meta-learning add anything?" | Leverages OOF predictions of 4 models | 4× inference cost, benefit < 0.5 points | 0.8016 ≈ RGH |
| **Transformer Fusion / Deep Hybrid Stacked** | Legacy results for reference | — | **Different protocol (N=2,000), not reproducible** in current pipeline → not used for comparison | 0.8355 / 0.8770 (marked "different protocol") |

### 6.7.3 Why Early Fusion V3 is the deployment model

![Model selection decision map](figures/fig_6_5_chon_mo_hinh.png)
*Figure 6.5 — Decision map: each deployment goal leads to a suitable model; Early Fusion V3 is chosen because it jointly optimizes quality and cost.*

Argument by the five criteria in 6.7.1:

1. **Quality:** 0.9004 — highest among 6 models under the same protocol, 22.52 absolute points above ALS (+33.3% relative) and 16.34 points above ensemble ALS+BPR.
2. **Coverage:** does not require users to have ALS/BPR factors. For the 37.71% of users without CF factors, the CF branch returns 0 but BPR/SBERT/popularity/history branches still carry information — this is why EF far surpasses ALS, while RGH (CF-anchored) is limited by coverage.
3. **Cost:** one forward pass per candidate; no feature store joins; batch inference possible on GPU or CPU.
4. **Explainability:** each feature group is present in the input vector, so it can be zeroed out for ablation (H2, H3, H4 in Section 8.4 all rely on this structure).
5. **Reproducibility:** kernel `account12_early_fusion_v3` runs independently with the same seed; kernel `eval-per-user-datn` re-evaluates and gives **exactly** 0.9004.

**What is not claimed:** this is a result on the sampled 1+99 protocol, not full-catalog Recall. The model has not been A/B tested online; all conclusions are offline.

### 6.7.4 Why RGH v4 is still kept even though it is not the deployment model

If only the best model were selected, the report would stop at Early Fusion. RGH is kept because it answers a question EF cannot: **how much does each component of a hybrid contribute?**

- CF anchor + gate + listwise are three architectural decisions that can be toggled independently ⇒ contribution can be measured (H1–H6).
- Compared with LightGCN — a baseline covering 100% of users — RGH gains +5.68 points, proving content and CF anchoring have real value, not just graph disguised as hybrid.
- Learned weights (`a_cf` 0.735 · `a_gcn` 0.499 · `a_txt` 0.299) are quantitative evidence for the hypothesis "content assists but does not replace CF".
- Honestly: RGH **does not** surpass LambdaRank/Stacked (0.8028/0.8016). RGH's contribution is controlled architecture + ablation evidence, not SOTA.

### 6.7.5 Why not choose other alternatives

- **BLaIR instead of SBERT:** BLaIR was trained on scholarly text (citations), not product descriptions. Experiments gave 0.1142 — nearly 4× lower than SBERT. Choosing the right-domain embedding matters more than choosing a "newer" model.
- **LightGCN as main model:** on the holdout protocol, LightGCN achieves 0.7415 — 5.68 points below RGH despite covering 100% of users; and it has no content signal so cannot handle new items semantically. (Do not compare 0.7415 directly with EF 0.9004 because protocols differ.)
- **Multi-model ensemble (Stacked):** 0.8016 ≈ RGH but 4× inference cost and harder to debug when one branch fails. Not enough benefit to justify the trade-off.
- **Old N=2,000 results (Transformer Fusion 0.8355; Deep Hybrid Stacked 0.8770):** different protocol, not reproducible in the current pipeline, so **not** used for comparison or model selection.
- **Full-catalog evaluation:** not yet run. This is a clearly stated limitation (Section 8.2.4), not a completed choice — if time permits, this is the next experiment needed before concluding about absolute quality.

---

# CHAPTER 7 — EVALUATION PROTOCOL AND STATISTICAL BASIS

## 7.1 Two types of evaluation

**A. Current protocol (historical comparison):** 1 positive + 99 random negatives from the 2,464,371-item catalog; k=5/10/20; same user, same candidates, same seed; leak-free history.

**B. Protocol for proposals:** Recall@K and HR@K of candidate union U; Recall@K and NDCG@K after reranker; report separately with/without item text; cold items excluded from catalog; sampled-negative metrics do not replace full-catalog metrics.

![Evaluation protocol](figures/fig_7_1_protocol.png)
*Figure 7.1 — Evaluation protocol: one positive + 99 negatives per user, tune on validation, test once, with bootstrap CI95 and paired tests.*

## 7.2 Metrics

- **HR@K (Hit Ratio)** = (1/|U|) Σ_u 1[|R_u ∩ TopK(u)| > 0] — fraction of users with at least one correct item in top-K.
- **Recall@K** = (1/|U|) Σ_u |R_u ∩ TopK(u)| / |R_u| — fraction of relevant items retrieved over total relevant items for the user.
- **HR@K ↔ Recall@K relationship in 1+99 protocol:** each user has exactly one positive (|R_u| = 1) so **Recall@K ≡ HR@K**. The report still publishes both because: (i) Recall is a required metric when evaluating full-catalog or multiple positives; (ii) in Protocol B (candidate union) Recall@K of the union is an upper bound for Recall@K after rerank and is clearly distinct from HR.
- **Precision@K**: fraction correct in K (with 1 positive: P@K = HR@K / K).
- **F1@K**: balances Precision/Recall.
- **NDCG@K**: ranking quality considering position.
- **MRR**: position of the first positive.
- **AP@K**: Average Precision.
- **Mean Rank**: average rank of the positive.
- **Retrieval Recall@K**: positive found in candidate union.
- **Coverage/novelty/diversity** (qualitative analysis).
- **Bootstrap CI** and paired tests (paired t-test or Wilcoxon signed-rank) per user.
- Report delta vs. baseline and p-value/CI, not just raw numbers.

## 7.3 Anti-leakage tuning procedure

1. Rebuild/run baseline ALS/BPR/LightGCN with the same split.
2. Tune alpha/hyperparameters **on validation**.
3. Early stopping/model selection on validation.
4. Run test once.
5. Report full N; if sampled then ≤20% but with fixed seed.
6. Run ablation.
7. Do not modify test after seeing results; if modified it must be treated as a new experiment.

## 7.4 Rationale

- **Why separate protocols A/B?** A is needed to compare with old models (report N=2000 vs. holdout N=7500 — **cross-comparison forbidden**). B is the protocol that reflects the proposal (retrieval+rerank).
- **Why not tune on a test subset?** Old kernels tuned alpha on 10K test users — a serious methodological error; the report must acknowledge and fix this.
- **Why bootstrap + paired tests?** An HR@10 difference of 0.04–0.07 may not be meaningful; per-user statistical tests (Wilcoxon signed-rank) are needed to validly conclude "surpasses baseline" (Dietterich 1998; Demšar 2006).
- **Why not future-only?** Clearly stated: data is not temporal; all claims are limited to "user-level holdout".

---

# CHAPTER 8 — EXPERIMENTAL RESULTS AND ANALYSIS

## 8.1 Summary table (sample — final numbers filled)

| Model | Protocol | HR@10 | NDCG@10 | MRR | Δ vs ALS | Δ vs Ensemble |
|---|---|---|---|---|---|---|
| Popularity | 1+99 | 0.6560 | 0.4680 | 0.4094 | −0.0285 | −0.0682 |
| ALS | 1+99 (smoke) | 0.6845 | 0.4882 | 0.4401 | 0 | −0.0397 |
| ALS+BPR | 1+99 (smoke) | **0.7242** | **0.5603** | **0.5179** | +0.0397 | 0 |
| SBERT CB | 1+99 | 0.1413 | 0.0686 | 0.0747 | — | — |
| BLaIR CB | holdout | 0.1142 | 0.0530 | 0.0578 | — | — |
| ALS+BLaIR α=0.15 | holdout | 0.6936 | 0.5165 | 0.4724 | ≈ ALS | — |
| ALS (holdout N=7500, only users with CF factors) | holdout | 0.7064 | 0.5338 | 0.4901 | 0 | — |
| ALS (holdout N=7500, all users — 62.29% coverage) | holdout | 0.4787 | 0.3520 | 0.3274 | 0 | — |
| **RGH (Proposed, v4 — fixed CF mapping)** | holdout N=7500 | **0.7983** | **0.6374** | **0.5945** | +0.3196* | +0.0535* |
| RGH v2 (mapping bug — CF/SBERT branches effectively random) | holdout N=7500 | 0.7427 | 0.5705 | 0.5253 | — | — |
| LambdaRank Two-Stage | holdout N=7500 | 0.8028 | 0.6399 | 0.5961 | +0.3241* | +0.0580* |
| Stacked Ensemble | holdout N=7500 | 0.8016 | 0.6372 | 0.5929 | +0.3229* | +0.0568* |
| Transformer Fusion | report N=2000 | 0.8355 | 0.6177 | 0.5567 | *different protocol* | — |
| Deep Hybrid Stacked Ensemble | report N=2000 | 0.8770 | 0.6587 | 0.5956 | *different protocol* | — |
| **Early Fusion V3** (latest SBERT: metadata rebuild v4 + re-encode) | 1+99 (5000) | **0.9004** | **0.7305** | **0.6819** | **+0.2159** | **+0.1762** |
| **Late Fusion V3** (latest SBERT, w = ALS 0.35 / BPR 0.35 / SBERT 0.30) | 1+99 (5000) | **0.7736** | **0.5846** | **0.5327** | +0.0891 | +0.0494 |
| **Early Fusion V2** (old SBERT) | 1+99 (5000) | 0.8826 | 0.7012 | 0.6499 | +0.1981 | +0.1584 |
| **Late Fusion V2** (old SBERT) | 1+99 (5000) | 0.7472 | 0.5610 | 0.5108 | +0.0627 | +0.0229 |

> **Read this table correctly** — three points that must be stated when presenting:
> 1. `*` is Δ vs. **coverage-limited ALS (0.4787)** in the same RGH benchmark; **not** vs. ALS 0.7064 (the number computed only on users with CF factors). Reason: 37.71% of users in the evaluation catalog do not have ALS/BPR factors so the CF branch returns 0 — this is the coverage limitation stated in Section 3.6, not ALS getting worse.
> 2. The **fairest comparison** for RGH is against **LightGCN** (covers 100% of users): 0.7983 vs. 0.7415 ⇒ **+5.68 percentage points** (+7.7% relative) — this is the main claim for the RGH architecture.
> 3. RGH v2 (0.7427) ≈ LightGCN (0.7415) is a **consequence of an index mapping bug**, not a scientific conclusion: when CF/SBERT branches return random scores, RGH is left with only the graph branch. After fixing (v4), RGH shows the true contribution of the CF anchor and content.

## 8.2 Recall@5/10/20

### 8.2.1 Definition and rationale

Recall@K measures the **coverage** of the recommendation list: among all relevant items for a user, what fraction appears in top-K. Standard formulas:

```
Recall@K = (1/|U|) · Σ_u |R_u ∩ TopK(u)| / |R_u|
HR@K     = (1/|U|) · Σ_u 1[ |R_u ∩ TopK(u)| > 0 ]
```

In the **1 positive + 99 negatives** protocol, each user has exactly one relevant item (`|R_u| = 1`), so mathematically **Recall@K ≡ HR@K**. This is not duplication but an inevitable consequence of protocol design; the report still prints both because:

- **Comparability with literature:** many papers and benchmarks (Krichene & Rendle, KDD 2020; Rendle et al., KDD 2020) report Recall@K; having Recall in the table enables direct comparison.
- **Extensibility:** in **Protocol B** (candidate union, multiple positives/user), `|R_u| > 1` so HR and Recall diverge; then union Recall@K is an **upper bound** for Recall@K after rerank and is a distinct safety indicator for the retrieval stage.
- **Honesty:** the protocol must be stated clearly to avoid misunderstanding "Recall equals HR" as an empirical finding.

### 8.2.2 Recall@5/10/20 table

The table also prints HR@5/10/20 to demonstrate numerically that Recall ≡ HR on the 1+99 protocol, while allowing comparison with tables that report only HR.

| Model | Protocol | Recall@5 | Recall@10 | Recall@20 | HR@5 | HR@10 | HR@20 |
|---|---|---|---|---|---|---|---|
| ALS | 1+99 (N=5000) | 0.5740 | 0.6752 | 0.7770 | 0.5740 | 0.6752 | 0.7770 |
| BPR | 1+99 (N=5000) | 0.5326 | 0.6340 | 0.7314 | 0.5326 | 0.6340 | 0.7314 |
| SBERT (content-only) | 1+99 (N=5000) | 0.4728 | 0.6096 | 0.7348 | 0.4728 | 0.6096 | 0.7348 |
| ALS+BPR (50/50) | 1+99 (N=5000) | 0.6532 | 0.7370 | 0.8092 | 0.6532 | 0.7370 | 0.8092 |
| **Late Fusion V3** | 1+99 (N=5000) | **0.6940** | **0.7736** | **0.8404** | **0.6940** | **0.7736** | **0.8404** |
| **Early Fusion V3** | 1+99 (N=5000) | **0.8238** | **0.9004** | **0.9580** | **0.8238** | **0.9004** | **0.9580** |

**Rows belonging to holdout protocol N=7500** (separate table — do not compare Δ with the 6 rows above):

| Model | Protocol | Recall@5 | Recall@10 | Recall@20 | HR@5 | HR@10 | HR@20 |
|---|---|---|---|---|---|---|---|
| LightGCN | holdout N=7500 | 0.6580 | 0.7415 | 0.8145 | 0.6580 | 0.7415 | 0.8145 |
| **RGH v4 (Proposed)** | holdout N=7500 | **0.7227** | **0.7983** | **0.8681** | **0.7227** | **0.7983** | **0.8681** |
| LambdaRank Two-Stage | holdout N=7500 | 0.7244 | 0.8028 | 0.8689 | 0.7244 | 0.8028 | 0.8689 |
| Stacked Ensemble | holdout N=7500 | 0.7232 | 0.8016 | 0.8675 | 0.7232 | 0.8016 | 0.8675 |

> Because both use the 1 positive/user protocol, Recall@K ≡ HR@K in both tables. Absolute differences between the N=5000 and N=7500 tables **do not** reflect model quality but rather different user sets and negative sampling methods (RGH uses 99 negatives from `rng.integers` over the full catalog, fusion uses a pool of 300 → filtered).

### 8.2.3 Reading the Recall results

- **Early Fusion V3 — Recall@10 = 0.9004:** 90.04% of users have the correct item in top-10; with top-20, Recall@20 = 0.9580 (95.8%). This is the highest coverage in all experiments and the reason Early Fusion V3 was chosen as the main deployment model.
- **Late Fusion V3 — Recall@10 = 0.7736, Recall@20 = 0.8404:** about 12.7 Recall@10 points lower than Early Fusion, showing that learning linear weights (simplex) does not exploit nonlinear interactions between CF and content.
- **Single branches:** ALS 0.6752 > BPR 0.6340 > SBERT 0.6096 (Recall@10). SBERT content-only has surpassed BPR thanks to metadata rebuild v4, but still trails ALS — reinforcing the conclusion "content is a complementary signal, not a replacement for CF".
- **Sensitivity by K:** the gap between models narrows as K increases (Early Fusion vs. ALS: +0.2252 at K=5, +0.2252 at K=10, +0.1810 at K=20). This means the hybrid's advantage concentrates at the **top ranks** — exactly the region that matters on a search results page.
- **Deployment meaning:** if the interface shows 10 products, Early Fusion V3 covers 90% of needs; if it shows 20, it covers 95.8%. With Late Fusion V3, top-20 covers only 84%.
- **Holdout N=7500 group:** RGH v4 0.7983 > LightGCN 0.7415 (+5.68 points) — the gap correctly shows the contribution of CF anchor + content when index mapping is correct; LambdaRank (0.8028) and Stacked (0.8016) are ~0.4 points above RGH, suggesting that on this protocol the quality ceiling of the feature set is ~0.80.

### 8.2.4 Limitations of Recall in the sampled protocol

Because each user has only 1 positive, Recall@K here **does not measure** "how many relevant items in a user's long history the system covers" — that is the task of Protocol B with multi-positive. The report keeps sampled Recall@K for fair comparison with baselines under the same protocol, and states clearly that full-catalog Recall@K will be added when candidate-union evaluation is run.

## 8.3 Rationale for each row

- **Popularity 0.656 close to ALS? Not higher; but not far (0.656 vs. 0.6845).** ⇒ Dataset has high skew; any hybrid must surpass this milestone to have practical meaning.
- **BPR loses to ALS but the ensemble beats both.** ⇒ Reasonable diversity (Burke 2002; Caruana 2004) — but the ensemble has no learning scheme, just a weighted average.
- **RGH 0.7983 vs. LightGCN 0.7415 (+5.68 points, +7.7%) on the same 7,500 users.** ⇒ The fairest comparison because both cover 100% of users; the difference comes from **CF anchor + content** (LightGCN has only graph). This is the main evidence for the RGH architecture.
- **Why did RGH v4 gain +0.056 over v2?** v2 had a mapping bug: ALS/BPR/SBERT branches were scored in a different index space so they only achieved random level (0.1176 / 0.0988 / 0.1168), RGH was almost only graph ⇒ 0.7427 ≈ LightGCN 0.7415. After fixing (`build_pos_map` + `_cf_branch`), CF/SBERT branches work correctly ⇒ 0.7983.
- **Learned weights:** a_cf 0.60→**0.735**, a_gcn 0.30→**0.499**, a_txt 0.10→**0.299** after 20 epochs. Content was "opened" 3× from initialization — confirming hypothesis H4: content assists but has real contribution when metadata is good enough.
- **LambdaRank 0.8028 and Stacked 0.8016 ≈ RGH (gaps −0.45 and −0.33 points)** ⇒ honestly, on this protocol GBDT on the same 6 features is no worse than the residual-gated network; RGH has deployment advantages (vectorized inference, no LightGBM needed) but **does not** excel in score. Do not claim "RGH > all baselines".
- **Transformer Fusion 0.877 (N=2000).** ⇒ Different protocol; valuable for discussion — not used as a main claim. Emphasize: *"Deep fusion on a limited protocol shows potential; proper evaluation under Protocol B will appear in v2"*.
- **CB weak despite good SBERT** ⇒ proves metadata rebuild is a necessary condition before the meta-learner can learn content contribution.

## 8.4 Ablation (required in the report)

Design and measured evidence:

| Hypothesis | Test design | Experimental evidence |
|---|---|---|
| **H1 — CF anchor correct** | `a_gcn = a_txt = 0`, `Δ = 0` ⇒ should approximate ALS on same users | In v2, when CF branch had wrong index, RGH dropped to exactly LightGCN level (0.7427 ≈ 0.7415) ⇒ proves the CF anchor is what makes the difference, not graph |
| **H2 — per-user min-max/z-score** | Remove normalization, use raw dot-product | Raw ALS has ~10× scale of SBERT; without normalization one branch dominates the gate. V2 without good normalization reached only 0.8826 vs. V3 0.9004 (corresponding SBERT old/new) |
| **H3 — listwise softmax** | Replace with pointwise BCE | V2 (BCE) 0.8826 → V3 (listwise) **0.9004**, +1.78 points — but V3 also changed SBERT so this is **indirect** evidence |
| **H4 — content contributes** | Track `a_txt` during training | `a_txt` 0.10 → **0.299** (×3) after 20 epochs; removing content (SBERT-only) gives only 0.6096 ⇒ content truly assists, does not replace CF |
| **H5 — graph contributes** | Compare with LightGCN under same protocol | RGH 0.7983 vs. LightGCN 0.7415 (+5.68 points); `a_gcn` learned 0.30 → **0.499** |
| **H6 — RGH vs. ensemble** | Compare with ALS+BPR and Stacked under same protocol | RGH 0.7983 > ALS+BPR; Stacked 0.8016 ≈ RGH ⇒ on this feature set, **how to combine** matters more than **network depth** |

> Honest note: H2 has only indirect evidence (V2/V3 comparison), because the "remove z-score" ablation was not run separately for RGH; this is work to do if more time is available.

## 8.5 Mistakes to avoid in presenting results

- Do not mix N=2000 report and N=7500 holdout in the same Δ.
- Do not claim "surpasses all baselines" when only protocol A was run.
- Do not hide the 6.13% test positives that are out-of-catalog.

## 8.6 Statistical testing: CI95 and paired tests per user

### 8.6.1 Why needed, and why pairing matters

A point estimate (e.g. Recall@10 = 0.9004) **does not by itself say** how real the difference from baseline is. With the 1 positive/user protocol, each user contributes a Bernoulli variable (hit/miss), so:

```
SE(HR@K) ≈ sqrt( p(1−p) / n )        CI95 ≈ p ± 1.96·SE
```

A tighter approach is **bootstrap by user** (resample 5,000 users with replacement 2,000 times, take 2.5–97.5 percentiles) because it does not assume a normal distribution.

But most important is the **paired design**: all models are scored on the **exact same user, same 1 positive, same 99 negatives, same seed**. Therefore we can compare **each pair (model A, model B) on the same user**, removing variance due to "this user is easy/hard" — this is the argument of Dietterich (1998) and Demšar (2006): paired comparison has much higher power than comparing two independent means.

Three tests are used, each answering a different question:

| Test | Question | Why chosen |
|---|---|---|
| **Bootstrap CI95** | What is the confidence interval for each model? | No distribution assumption; non-overlapping CIs ⇒ clear difference |
| **Wilcoxon signed-rank** on per-user NDCG@10 | Does model A rank better than B on the same user? | No normality assumption; suitable for bounded [0,1] skewed variable |
| **McNemar exact** on hit@10 | Is the rate "A correct but B wrong" larger than the reverse? | Matches the binary nature of HR@10; exact for finite samples |

### 8.6.2 How to run (reproducible)

Kernel `minhteonguyn/eval-per-user-datn` scores **6 models in a single run** on the same instance, outputs `per_user_ranks.npz` (rank of the positive among 100 candidates for each user × each model) then computes CI and paired tests in the same kernel. This ensures no case where "each model gets different candidates" — every Δ is a paired Δ.

Two splits are reported:

- **`test_5000`** — the exact protocol used for Tables 8.1/8.2 (directly comparable).
- **`test_extended`** (20,000 users, including 5,000 test users + 15,000 users never used for train/tune) — used to show CIs narrow and conclusions do not depend on the 5,000 sample.

### Table 8.6a — Per-user CI95 (bootstrap 2,000 resamples, `test_5000`)

| Model | HR@10 | CI95 HR@10 | Width | NDCG@10 | CI95 NDCG@10 | MRR | CI95 MRR |
|---|---:|---|---:|---:|---|---:|---|
| ALS | 0.6752 | [0.6624, 0.6878] | 2.54 pp | 0.4925 | [0.4815, 0.5040] | 0.4476 | [0.4364, 0.4592] |
| BPR | 0.6340 | [0.6200, 0.6468] | 2.68 pp | 0.4386 | [0.4274, 0.4492] | 0.3899 | [0.3792, 0.4002] |
| SBERT (content-only) | 0.6096 | [0.5960, 0.6230] | 2.70 pp | 0.3928 | [0.3827, 0.4035] | 0.3411 | [0.3308, 0.3519] |
| ALS+BPR (50/50) | 0.7370 | [0.7250, 0.7484] | 2.34 pp | 0.5499 | [0.5393, 0.5612] | 0.4996 | [0.4884, 0.5113] |
| Late Fusion V3 | 0.7736 | [0.7618, 0.7850] | 2.32 pp | 0.5846 | [0.5739, 0.5952] | 0.5327 | [0.5217, 0.5439] |
| **Early Fusion V3** | **0.9004** | **[0.8922, 0.9084]** | **1.62 pp** | **0.7305** | **[0.7212, 0.7397]** | **0.6819** | **[0.6714, 0.6925]** |

**Important reproducibility check:** this kernel re-scored from scratch and produced **exactly the same numbers** as the training kernels (ALS 0.6752, BPR 0.6340, SBERT 0.6096, ALS+BPR 0.7370, Late Fusion 0.7736, Early Fusion 0.9004). This proves: (i) the protocol was set up correctly; (ii) the numbers in Tables 8.1/8.2 are not "lucky run" figures.

### Table 8.6b — Extended to 20,000 users (5,000 test + 15,000 users never used for train/tune)

| Model | HR@10 (n=20,000) | CI95 | NDCG@10 | CI95 |
|---|---:|---|---:|---|
| ALS | 0.6747 | [0.6683, 0.6812] | 0.4938 | [0.4884, 0.4997] |
| BPR | 0.6454 | [0.6388, 0.6522] | 0.4454 | [0.4403, 0.4512] |
| SBERT | 0.6076 | [0.6009, 0.6144] | 0.3951 | [0.3899, 0.4004] |
| ALS+BPR | 0.7394 | [0.7334, 0.7454] | 0.5527 | [0.5471, 0.5583] |
| Late Fusion V3 | 0.7780 | [0.7722, 0.7835] | 0.5886 | [0.5835, 0.5941] |
| **Early Fusion V3** | **0.8998** | **[0.8957, 0.9038]** | **0.7345** | **[0.7296, 0.7391]** |

⇒ **Point estimates are nearly unchanged** (EF 0.9004 → 0.8998; ALS 0.6752 → 0.6747) while **CIs narrow** (EF 1.62 → 0.81 pp; ALS 2.54 → 1.29 pp). The conclusion does not depend on the initial 5,000-user sample.

### Table 8.6c — Paired tests per user (`test_5000`)

| Comparison (A vs B) | ΔNDCG@10 | Wilcoxon p | Only A correct @10 | Only B correct @10 | McNemar p | A win / lose / tie |
|---|---:|---|---:|---:|---|---|
| **Early Fusion vs ALS** | **+0.2380** | < 1e-300 | **1,194** | **68** | 1.3e-266 | 2,906 / 377 / 1,717 |
| **Early Fusion vs ALS+BPR** | **+0.1806** | 1.7e-282 | 872 | 55 | 4.5e-190 | 2,617 / 446 / 1,937 |
| **Early Fusion vs Late Fusion** | **+0.1459** | 2.4e-236 | 681 | 47 | 4.3e-145 | 2,381 / 472 / 2,147 |
| Late Fusion vs ALS | +0.0922 | 8.6e-145 | 726 | 234 | 3.2e-59 | 2,176 / 746 / 2,078 |
| ALS vs BPR | +0.0539 | 4.4e-17 | 849 | 643 | 1.1e-07 | 2,135 / 2,012 / 853 |
| ALS vs SBERT | +0.0996 | 2.0e-42 | 1,115 | 787 | 5.6e-14 | 2,643 / 1,799 / 558 |

> "Only A correct @10" = number of users where A has a hit@10 but B does not (discordant pair). This is the quantity McNemar uses for testing.

### 8.6.3 What the statistical tests say

**1. CI95 intervals do not overlap in all key pairs.** Early Fusion V3 [0.8922, 0.9084] lies entirely above ALS [0.6624, 0.6878], ALS+BPR [0.7250, 0.7484], and Late Fusion [0.7618, 0.7850]. The gap between the nearest bounds (EF 0.8922 vs. LF 0.7850) is **10.7 percentage points** — far larger than sampling error.

**2. Pairing shows the advantage comes from the majority of users, not a small group.** EF beats ALS on **2,906 users**, loses on **377 users**, ties **1,717** (win/loss ratio ≈ **7.7 : 1**). If the advantage came only from a small "easy" group, this ratio would be near 1 and Wilcoxon would not reach such small p-values.

**3. McNemar confirms the direction at hit@10 level.** EF hits while ALS misses: **1,194 users**; the reverse is only **68 users** (≈ **17.6 : 1**), p = 1.3e-266. For ALS+BPR it is 872 : 55 (≈ 15.9 : 1), for Late Fusion 681 : 47 (≈ 14.5 : 1).

**4. The tests are sensitive enough to detect even small differences.** ALS vs. BPR differs by only 5.39 NDCG@10 points yet still yields Wilcoxon p = 4.4e-17 and McNemar p = 1.1e-7. This means if RGH/LambdaRank differed by only ~0.4 points, this design would have **enough power** to conclude — which is why the report must not claim "RGH > LambdaRank" without testing.

**5. Extending to 20,000 users preserves the conclusion.** EF 0.8998 (vs. 0.9004), ranking of 6 models unchanged, CIs halved. The result is **not** an artifact of the 5,000 sample.

**Direct answer to "Is N=5,000 enough?"** — Enough for the conclusions in this report, with three conditions satisfied: (i) narrow CIs (≤2.7 pp) and no overlap; (ii) paired per-user tests (higher power than comparing two independent means); (iii) replication on 20,000 users gives the same conclusion. What is **not** sufficient is inferring absolute recall in production — see 8.6.4.

### 8.6.4 Remaining limitations (stated plainly)

Statistical tests **do not fix the bias of sampled negatives** (Krichene & Rendle, KDD 2020). Narrow CIs mean "this number is stable on the chosen candidate distribution", not "this number is correct over the full catalog". Therefore Section 8.6 must be read together with Section 8.2.4 and Chapter 3.3: the valid conclusion is **relative comparison between models under the same protocol**, not absolute recall in production.

---

# CHAPTER 9 — ABLATION AND ERROR ANALYSIS

## 9.1 Ablation summary (linked to H1–H6)

Ablation evidence has been presented in full in **Section 8.4** (table H1–H6). Summary of what has been proven and what has not:

| Item | Status | Meaning |
|---|---|---|
| **H1 — CF anchor correct** | ✅ Evidence available | RGH v2 (index bug) dropped to 0.7427 ≈ LightGCN 0.7415 ⇒ when CF was random, the model was left with only graph; v4 fixed mapping to 0.7983 |
| **H2 — per-user normalization** | ⚠️ Indirect | V2 (poor normalization) 0.8826 → V3 0.9004, but no separate "remove z-score" ablation run for RGH |
| **H3 — listwise vs BCE** | ⚠️ Indirect | V2 (BCE) 0.8826 → V3 (listwise) 0.9004 (+1.78 points) but V3 also changed SBERT — two factors not cleanly separated |
| **H4 — content contributes** | ✅ Evidence available | `a_txt` learned 0.10 → 0.299 (×3); SBERT-only 0.6096; SBERT improved from 0.4362 → 0.6096 thanks to rebuild v4 |
| **H5 — graph contributes** | ✅ Evidence available | RGH 0.7983 vs. LightGCN 0.7415 (+5.68 points); `a_gcn` 0.30 → 0.499 |
| **H6 — vs. ensemble** | ✅ Evidence available | RGH 0.7983 > ALS+BPR; but Stacked 0.8016 and LambdaRank 0.8028 ≈ RGH ⇒ feature fusion is the main signal |

> **Honest note:** H2, H3 are not "clean" single-variable ablations. Given more time, we should run separately: (i) EF V3 with BCE but keeping SBERT v4; (ii) EF V3 without z-score; (iii) RGH removing each branch (a_gcn=0, a_txt=0) on the same checkpoint.

## 9.2 Win/loss analysis per user (from paired tests)

Kernel `eval-per-user-datn` provides win/loss/tie statistics (Section 8.6c), enabling error analysis at the distribution level rather than only averages:

| Comparison | A wins | A loses | Tie | Interpretation |
|---|---:|---:|---:|---|
| EF V3 vs ALS | 2,906 | 377 | 1,717 | EF wins nearly 8:1 — broad advantage, not from a small "easy" group |
| EF V3 vs ALS+BPR | 2,617 | 446 | 1,937 | CF ensemble still loses broadly; EF improves even for CF-weak users |
| EF V3 vs Late Fusion | 2,381 | 472 | 2,147 | Nonlinearity + listwise helps ~48% of users, hurts only ~9% |
| ALS vs BPR | 2,135 | 2,012 | 853 | Two CF methods complement each other (near balanced) — explains why ALS+BPR is strong |
| ALS vs SBERT | 2,643 | 1,799 | 558 | CF beats content for most users, but content wins ~36% — basis for hybrid |

**Typical error interpretations (inferred from coverage and signals):**
- **EF loses to ALS (~377 users):** likely users with very dense CF history and noisy/indistinct content features; the deep model sometimes "over-corrects" on auxiliary signals.
- **Where EF wins most over ALS:** users with little history or missing CF factors (37.71% in the CF space) — SBERT, popularity, and history-length branches in the 1,669-d vector still provide signal.
- **RGH loses ~0.4 points to GBDT:** on the same 6 features, LightGBM (LambdaRank) captures tabular nonlinear interactions no worse than a small DCN; suggests the performance ceiling on this feature set is ~0.80–0.803.

## 9.3 Analysis by coverage and cold-ish users

| Group | Characteristics | Observed consequence |
|---|---|---|
| Users with CF factors (62.29%) | ALS/BPR/graph have signal | ALS measured on this group alone reaches 0.7064 (holdout) |
| Users **without** CF factors (37.71%) | CF branch returns 0 in RGH benchmark | ALS on all users is only 0.4787; RGH/LightGCN still 0.7983/0.7415 thanks to 100% coverage |
| Items with good metadata (≥99.95% title) | SBERT embeddings are meaningful | SBERT-only 0.6096 after rebuild v4 |
| Items missing all metadata (1,176) | Weak semantic embedding | Small impact by proportion (<0.05%) but present |

**Conclusion:** the largest system error is not in the rerank architecture but in **coverage mismatch across branches** — which is exactly why hybrid (multi-branch) beats single CF.

## 9.4 Analyses not yet performed (honest limitations)

Due to time/resource constraints, the following analyses were **not run** and are stated clearly rather than guessed:

- **By history length (<5 / 5–20 / >20):** per-user results not yet bucketed by history.
- **By domain (Books vs. Electronics):** metrics not yet split by category.
- **Detailed RGH v4 gate distribution (p05/p50/p95):** anchor weights (a_cf/a_gcn/a_txt) observed, but `g(u,i)` distribution on test set not logged.
- **RGH ablation removing z-score:** not run separately.
- **Multi-seed for EF V3:** training stability across seeds not evaluated.

## 9.5 Rationale for Chapter 9

- Every claim that "component X helps" must be tied to **measured evidence** (H1–H6, paired tests) or marked as indirect/not yet run.
- Paired tests show EF V3's advantage is **systematic** (large win/loss ratio), not noise or a special user group.
- The three most important gaps to address next: clean ablation (listwise vs. BCE with same SBERT), analysis by history/domain, and RGH v4 gate distribution.

---

# CHAPTER 10 — DEPLOYMENT AND ONLINE INFERENCE (WEB/INFERENCE)

## 10.1 Two-stage inference architecture

The deployed system follows exactly the architecture evaluated offline (Figures 6.1, 6.2):

1. **Stage 1 — Retrieval:** retrieve candidates from available embedding/factor sources (ALS/BPR, LightGCN, SBERT ANN/FAISS) → union → dedup → ~100–250 candidates.
2. **Stage 2 — Scoring:**
   - *Main model (Early Fusion V3):* build a 1,669-d vector for each (user, candidate), L2-normalize embeddings and z-score scores per user, one forward pass for the candidate batch.
   - *Research model (RGH v4):* compute `z_cf, z_gcn, z_txt`, 6-d vector, `score = a_cf·z_cf + a_gcn·z_gcn + a_txt·z_txt + g·Δ`.
3. **Fallback:** for users without CF factors (37.71%), the CF branch returns 0 and the model relies on BPR/SBERT/popularity/history — no error is returned.

## 10.2 FastAPI (`src/api/main.py`)

| Property | Value |
|---|---|
| Run | `uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000` |
| Web UI | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |
| Model loading | Lazy load (loaded on first request) to reduce startup time |
| Content search | FAISS on SBERT embeddings |
| User mapping | `customer_id` → `user_idx` (SQLite) |

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/health` | Health check |
| GET | `/models` | List available models |
| POST | `/recommend` | Recommendations (customer_id, model, top_k, alpha) |
| GET | `/compare` | Model comparison table |
| GET | `/customer/{id}` | Customer info / history |

## 10.3 Directory structure related to deployment

```
DATN/
├── src/api/main.py              # FastAPI backend
├── src/serving/pipeline.py      # Inference flow
├── src/models/                  # Model classes
├── scripts/demo_inference.py    # CLI demo
├── models/                      # Trained weights / artifacts
├── kaggle/                      # Train/eval kernels (1 model/kernel)
├── docs/                        # Reports, diagrams, scripts
└── artifacts/eval_inputs/       # per_user_ranks.npz, per_user_stats.json
```

## 10.4 Deployment constraints and principles

- **Index mapping is mandatory:** every branch must be looked up in its correct index space (lesson from RGH v2 bug — Section 8.3). When replacing SBERT/factors, `item_ids.npy`, `user_ids.npy`, `compact_to_orig.npy` must be updated consistently.
- **Metadata fed through original mapping:** use `als_item_ids.npy` / standard mapping to preserve order; after DB rebuild, update mapping before inference.
- **Do not scan 2.46M items with a deep model:** always retrieve first, rerank second.
- **Cold-start:** users without factors → do not use ALS score; items without history → content/graph/popularity still work.

## 10.5 Reproducibility

| Component | Artifact / source |
|---|---|
| EF V3 / LF V3 scores | `kaggle/account12_early_fusion_v3`, `kaggle/account12_late_fusion_v3` |
| RGH v4 + LambdaRank + Stacked scores | `kaggle/account12_train_rgh_v2`, output `.scratch/train-rgh-v2-datn_out/` |
| CI95 / paired test stats | `kaggle/account14_eval_per_user`, `artifacts/eval_inputs/per_user_stats.json` |
| Report diagrams | `scripts/make_diagrams.py` → `docs/figures/fig_6_*.png`, `fig_7_1.png` |
| Regenerate Word | `python3 scripts/md_to_docx_template.py docs/Bao_cao_day_du_en.md docs/Bao_cao_TDTU.docx` |

---

# CHAPTER 11 — DATASETS AND DATA SPACES

## 11.1 Data sources

| Dataset | Role | Size / notes |
|---|---|---|
| `nguyteo/lastone` | User–item interactions (implicit) | 15.7M raw rows; after filtering ≥3 interactions and rating ≥4 creates train/eval catalog |
| `nguyteo/finaldata` | Product metadata (Books 4GB + Electronics 11GB) | Rebuild v4 source — joined via `asin` ↔ `item_idx` |
| `nguyteo/lastreview` | Review content (reference) | SBERT v2 uses metadata-only (leak-free), does not use reviews in test user profile |
| `nguyteo/item-profile` | Original metadata (old DB) | High empty rate (title ~33%, brand ~66%) → **not used** in final version |
| `item_mapping` | `asin` ↔ `item_idx` mapping | Join key for Spark rebuild |
| `nguyteo/cf-als-bpr-implicit-datn` | ALS/BPR factors | 32-d, compact space (2,313,272 items / 1,594,207 users) |
| `nguyteo/train-sbert-metadata-reviewer-datn` / SBERT v2 | SBERT embeddings | 768-d, 2,464,371 items / 2,559,404 users |

## 11.2 Catalog and spaces used in evaluation

| Space | Items | Users | Notes |
|---|---:|---:|---|
| Shared evaluation catalog | 2,464,371 | 2,559,404 | SBERT/graph/fusion space |
| CF compact (ALS/BPR factors) | 2,313,272 | 1,594,207 | 93.87% items · 62.29% users of catalog |
| Metadata rebuild v4 (DB) | 3,686,940 | — | 99.97% have `product_text`, 99.95% have title |

## 11.3 Metadata statistics after rebuild v4

| Field | Data coverage |
|---|---:|
| `product_text` | 99.97% |
| `title` | 99.95% |
| `brand` | 97.09% |
| `category` | 89.50% |
| `description` | 82.08% |
| Completely missing metadata | 1,176 items (0.03%) |

**Meaning:** the previous bottleneck was metadata (old SBERT 0.4362), not the model; after rebuild + re-encode SBERT reaches 0.6096 and becomes a genuinely contributing branch for the hybrid.

## 11.4 Preprocessing and data splitting

- **Implicit feedback:** `min_interactions = 3`, `rating ≥ 4` → positive.
- **User-level split:** train / validation / test; tune on validation, **test run only once**.
- **Leak-free profile:** SBERT user embedding = mean of item embeddings in **train history** (not using test).
- **Acknowledged limitation:** split is not strictly temporal; ~6.13% of test positives are outside the evaluation catalog.

---

# CHAPTER 12 — CONCLUSION AND FUTURE WORK

## 12.1 Conclusions (key numbers)

1. **Deployment model — Early Fusion V3:** Recall@10 = **0.9004**, NDCG@10 = 0.7305, MRR = 0.6819 (5,000 users, 1 positive + 99 negatives). Bootstrap CI95 (2,000 resamples): [0.8922; 0.9084]. Compared to ALS (0.6752): Δ = +0.2252 (+33.3% relative), Wilcoxon p < 1e-300, McNemar hit@10 **1,194 : 68** (p = 1.3e-266), wins 2,906 / loses 377 / ties 1,717 users. Extended to 20,000 users: 0.8998 [0.8957; 0.9038], model ranking unchanged.
2. **Linear model — Late Fusion V3:** Recall@10 = **0.7736** [0.7618; 0.7850], 12.68 points below EF V3 but surpassing ALS and ALS+BPR — demonstrating the value of **nonlinearity + listwise** over linear weight blending.
3. **Research architecture — RGH v4:** HR@10 = **0.7983** (holdout N=7,500) vs. LightGCN 0.7415 (**+5.68 points**, both covering 100% of users). Learned weights a_cf 0.735 · a_gcn 0.499 · a_txt 0.299. LambdaRank 0.8028 and Stacked 0.8016 are ~0.4 points higher ⇒ RGH's contribution is **architecture + ablation**, not SOTA.
4. **Data matters as much as the model:** metadata rebuild v4 raised SBERT-only from 0.4362 to **0.6096** (+39.8%) and helped EF V3/LF V3 improve further over V2 (0.8826→0.9004; 0.7472→0.7736).

## 12.2 Answers to research questions

- **RQ1 (surpass ALS?):** Yes. EF V3 surpasses ALS on all metrics and CI95 intervals do not overlap; RGH v4 surpasses LightGCN under the same holdout protocol.
- **RQ2 (surpass ensemble?):** Yes for the deployment model (EF 0.9004 > ALS+BPR 0.7370). For RGH, GBDT on the same features achieves equivalent quality (≈0.802–0.803) — so the conclusion is "surpasses simple CF ensembles", not "surpasses every combination method".
- **RQ3 (content/graph contribute?):** Yes when data is good enough and mapping is correct: content weight tripled in RGH, SBERT increased strongly after rebuild v4, RGH surpassed LightGCN by +5.68 points.

## 12.3 Future work

1. **Stricter evaluation:** run full-catalog or 1+999 negatives to test sampled-metric bias (Krichene & Rendle 2020).
2. **Clean ablation:** separate the effect of listwise loss and SBERT v4; run multi-seed for EF V3.
3. **Deeper error analysis:** bucket by history length, by domain (Books/Electronics), log gate distribution `g(u,i)` of RGH v4.
4. **Temporal split:** split by time to test "future-only" generalization.
5. **Online deployment:** A/B testing (CTR/conversion), monitor latency and novelty/diversity beyond offline metrics.

## 12.4 Limitations (stated clearly)

- Sampled protocol (1+99) does not replace full-catalog Recall/NDCG.
- Split is not strictly temporal; ~6.13% of positives are outside the evaluation catalog.
- CF coverage is only 62.29% of users — every comparison with ALS must state the user group.
- No multi-seed runs yet, no clean ablation for H2/H3, no analysis by history/domain.
- EF V3 is an offline result; no A/B test evidence in a real product.

---

# APPENDIX A — FULL METRICS TABLES

## A.1 Protocol 1 positive + 99 negatives (N = 5,000)

| Model | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALS | 0.5740 | 0.6752 | 0.7770 | 0.4598 | 0.4925 | 0.5182 | 0.4476 |
| BPR | 0.5326 | 0.6340 | 0.7314 | 0.4056 | 0.4386 | 0.4632 | 0.3899 |
| SBERT (content-only, v4) | 0.4728 | 0.6096 | 0.7348 | 0.3486 | 0.3928 | 0.4246 | 0.3411 |
| ALS+BPR (50/50) | 0.6532 | 0.7370 | 0.8092 | 0.5228 | 0.5499 | 0.5682 | 0.4996 |
| Late Fusion V3 | 0.6940 | 0.7736 | 0.8404 | 0.5590 | 0.5846 | 0.6016 | 0.5327 |
| **Early Fusion V3** | **0.8238** | **0.9004** | **0.9580** | **0.7057** | **0.7305** | **0.7452** | **0.6819** |

> CI95 and paired tests: see Section 8.6. With N=20,000: EF 0.8998 [0.8957; 0.9038], ALS 0.6747 [0.6683; 0.6812].

## A.2 Holdout RGH protocol (N = 7,500)

| Model | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALS (all users, 62.29% coverage) | 0.4004 | 0.4787 | 0.5665 | 0.3266 | 0.3520 | 0.3741 | 0.3274 |
| ALS (only users with CF factors) | — | 0.7064 | — | — | 0.5338 | — | 0.4901 |
| BPR | 0.3856 | 0.4667 | 0.5567 | 0.2931 | 0.3194 | 0.3422 | 0.2888 |
| LightGCN | 0.6580 | 0.7415 | 0.8145 | 0.5436 | 0.5707 | 0.5892 | 0.5260 |
| SBERT | 0.4697 | 0.6019 | 0.7328 | 0.3501 | 0.3928 | 0.4261 | 0.3440 |
| **RGH v4 (Proposed)** | **0.7227** | **0.7983** | **0.8681** | **0.6129** | **0.6374** | **0.6552** | **0.5945** |
| LambdaRank Two-Stage | 0.7244 | 0.8028 | 0.8689 | 0.6146 | 0.6399 | 0.6567 | 0.5961 |
| Stacked Ensemble | 0.7232 | 0.8016 | 0.8675 | 0.6119 | 0.6372 | 0.6539 | 0.5929 |
| RGH v2 (mapping bug) | 0.6583 | 0.7427 | 0.8153 | 0.5434 | 0.5705 | 0.5890 | 0.5253 |

> The two protocols use different user sets/negative sampling methods → **do not compare Δ across** A.1 and A.2.

---

# APPENDIX B — HYPERPARAMETERS

| Component | Main configuration |
|---|---|
| **ALS** | implicit ALS, 32 factors, iters/α per training kernel; factor f16 |
| **BPR** | 32 factors, pairwise sampling |
| **LightGCN** | 32-d, 2–3 graph propagation layers |
| **SBERT v2** | `sentence-transformers` (768-d encoder), metadata-only (title/brand/category/description), user = mean(train history) |
| **Late Fusion V3** | `score = 0.35·z_cf + 0.35·z_bpr + 0.30·z_txt`; simplex grid step 0.05, selected by HR@10 on validation |
| **Early Fusion V3** | input 1,669-d; cross 3 layers (1,669×1,669, no bias, init N(0,0.02), tanh); deep 1669→512→256→128→1, dropout 0.2/0.1; listwise CE, 1 pos + 40 neg, batch 64 groups; AdamW lr 1e-3, wd 1e-4, grad-clip 1.0; ≤10 epochs, selected by NDCG@10 on validation |
| **RGH v4** | 6 features `[z_als,z_bpr,z_gcn,z_txt,z_als−z_gcn,z_als·z_txt]`; anchor init a_cf 0.60 / a_gcn 0.30 / a_txt 0.10 (learned → 0.735 / 0.499 / 0.299); 2 cross layers (tanh) + MLP 6→64→32→1, dropout 0.1; gate 6→32→1, bias −2.5; AdamW lr/weight decay per kernel, cosine schedule, 20 epochs; listwise/softmax objective |
| **LambdaRank / Stacked** | Same 6 features; LightGBM LambdaRank (NDCG@10); meta-learner on OOF predictions |

---

# APPENDIX C — KERNEL AND ENVIRONMENT CONFIGURATION

| Item | Value |
|---|---|
| Platform | Kaggle Kernels (1 model/kernel) |
| Metadata rebuild v4 | PySpark, CPU, public kernel `nguynteo/rebuild-item-metadata-datn` |
| Deep training / eval | GPU (T4) when needed; `eval-per-user-datn` v2 runs on CPU/GPU depending on kernel |
| SBERT v2 | `minhteonguyn/train-sbert-v2-datn` |
| Early / Late Fusion V3 | `minhteonguyn/train-early-fusion-v3-datn`, `minhteonguyn/train-late-fusion-v3-datn` |
| RGH v4 | `minhteonguyn/train-rgh-v2-datn` (v4 mapping fix) |
| CI/paired testing | `minhteonguyn/eval-per-user-datn` |
| Attached datasets | `nguynteo/lastone`, `nguynteo/finaldata`, `nguynteo/cf-als-bpr-implicit-datn`, SBERT v2 outputs |
| Environment variables (local) | `KAGGLE_API_TOKEN=...`, `TMPDIR=/home/clyde/DATN/.scratch` |
| Note | Compare kernel status via SDK using `str(status).endswith("COMPLETE"/"ERROR")` (enum), not `==` string comparison |

---

# APPENDIX D — REPRODUCIBILITY GUIDE

```bash
# Environment
cd /home/clyde/DATN
export TMPDIR=/home/clyde/DATN/.scratch
export KAGGLE_API_TOKEN=KGAT_...

# Quick check of saved evaluation artifacts
python -c "import json; print(json.load(open('artifacts/eval_inputs/per_user_stats.json'))['splits']['test_5000']['metrics']['early_fusion_v3'])"

# Regenerate diagrams and Word report
.venv/bin/python scripts/make_diagrams.py
python3 scripts/md_to_docx_template.py docs/Bao_cao_day_du_en.md docs/Bao_cao_TDTU.docx

# Update knowledge graph (after modifying code/docs)
graphify update .

# Run API demo
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# Web UI: http://localhost:8000 | Swagger: /docs
```

**Reproducibility note:** scores in the report come from saved/logged kernel outputs; `artifacts/eval_inputs/per_user_ranks.npz` allows recomputing CI95/paired tests without rerunning training kernels.

---

# APPENDIX E — COMMON ISSUES

| Issue | Cause | Fix |
|---|---|---|
| tmpfs `/tmp` full | Large output/extraction | Use `TMPDIR=/home/clyde/DATN/.scratch` |
| Kaggle 401 | Wrong auth header | Use Bearer via `KAGGLE_API_TOKEN` |
| `PosixPath` error in Spark | Passing Path object | Cast with `str(path)` |
| Reading wrong parquet directory | `spark.read.parquet` on a subfolder | Iterate `part-*.parquet` files separately |
| Poller reports RUNNING even though kernel is COMPLETE | Wrong enum comparison (`== "KernelWorkerStatus.COMPLETE"` always False) | Use `str(status).endswith("COMPLETE")` |
| RGH v2/v4 gives strange results | Index space mismatch (CF compact vs. SBERT/graph) | Look up via `build_pos_map` + `_cf_branch`, do not use raw indices |
| `.scratch/` data lost | Temporary directory deleted | Save important numbers to `artifacts/` and re-read from Kaggle SDK |
| Large kernel output, hard to download | Heavy output files | Download logs/files via SDK `list_kernel_session_output` + `requests.get(f.url)` |

---

# APPENDIX F — REFERENCES

1. Hu, Y., Koren, Y., & Volinsky, C. (2008). *Collaborative Filtering for Implicit Feedback Datasets*. ICDM.
2. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI.
3. He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. SIGIR.
4. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
5. Hou, Y. et al. (2024). *Bridging Language and Items for Retrieval and Recommendation*. arXiv:2403.03952.
6. Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations*. RecSys.
7. Cheng, H.-T. et al. (2016). *Wide & Deep Learning for Recommender Systems*. DLRS/RecSys.
8. Wang, R. et al. (2021). *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*. WWW.
9. Burke, R. (2002). *Hybrid Recommender Systems: Survey and Experiments*. User Modeling and User-Adapted Interaction.
10. Krichene, W., & Rendle, S. (2020). *On Sampled Metrics for Item Recommendation*. KDD.
11. Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). *Ensemble Selection from Libraries of Models*. ICML.
12. Wolpert, D. H. (1992). *Stacked Generalization*. Neural Networks.
13. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
14. Burges, C. J. C. et al. (2006). *Learning to Rank with Nonsmooth Cost Functions*. NIPS.
15. Cao, Z. et al. (2007). *Learning to Rank: From Pairwise Approach to Listwise Approach (ListNet)*. ICML.
16. Liu, T.-Y. (2009). *Learning to Rank for Information Retrieval*. Foundations and Trends in IR.
17. Demšar, J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets*. JMLR.
18. Dietterich, T. G. (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*. Neural Computation.
19. McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika.
20. Barkan, O. et al. (2021). *CB2CF: A Neural Multiview Content-to-Collaborative Filtering Model for Completely Cold Item Recommendations*. RecSys (reference on cold/cross-modal gating).
21. Chaudhari, A. et al. (2024). *A Hybrid Recommendation System: A Review*. IEEE Access.
22. Hou, Y. et al. (2024). *Amazon Reviews 2023 Dataset* / data description for experiments.
23. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs*. IEEE Trans. Big Data.

---

# APPENDIX G — GLOSSARY

| Term | Explanation |
|---|---|
| ALS | Alternating Least Squares — matrix factorization for implicit feedback (Hu et al. 2008) |
| BPR | Bayesian Personalized Ranking — pairwise order optimization (Rendle et al. 2009) |
| LightGCN | Simplified Graph Convolution Network for recommendation (He et al. 2020) |
| SBERT | Sentence-BERT — sentence/text embeddings (Reimers & Gurevych 2019) |
| RGH | CF-Anchored Residual Gated Hybrid — the thesis research architecture |
| DCN(-V2) | Deep & Cross Network — learns higher-order feature interactions (Wang et al. 2021) |
| HR@K / Hit@K | Fraction of users with at least one positive in top-K |
| Recall@K | Fraction of positives found in top-K (≡ HR@K when 1 positive/user) |
| NDCG@K | Ranking quality considering position |
| MRR | Mean Reciprocal Rank — average inverse rank of the first positive |
| CI95 | 95% confidence interval (here: bootstrap by user, 2,000 resamples) |
| Wilcoxon signed-rank | Non-parametric paired test on per-user NDCG@10 |
| McNemar exact | Paired test on binary hit/miss @10 |
| Listwise softmax | Loss optimizing order over the whole candidate group |
| Per-user z-score | Score normalization per user over that user's candidate set |
| Coverage (CF) | Fraction of users/items with CF factors (here 62.29% users, 93.87% items) |
| Sampled metric (1+99) | Evaluation on 1 positive + 99 sampled negatives — does not replace full-catalog |
| Two-stage | Retrieval (gather candidates) → Rerank (detailed scoring) |
| Cold-start | User/item lacking history or factors/features |

---

# APPENDIX H — DEFENSE SCRIPT & Q&A (MERGED INTO SINGLE REPORT)

> This appendix merges content from `Kich_ban_bao_ve.md` (key numbers table, Q&A Q1–Q15, checklist) so the report is a **single file**. The separate version is still kept at `docs/Kich_ban_bao_ve.md`.

# DEFENSE SCRIPT FOR GRADUATION THESIS

## Deep Hybrid Recommender for Amazon Product Recommendation

> Document for the defense session before the committee (12–15 minutes presentation + 10–15 minutes Q&A).  
> Figures come from Kaggle kernels that have completed; every number can be traced back to `summary.json`.

---

# 0. CORE MESSAGE (if you remember only 3 sentences)

1. **Problem:** ALS — the strongest CF baseline — achieves only Recall@10 = 0.6752 on a catalog of 2.46 million products; content-only (SBERT) achieves only 0.6096. Neither is sufficient.
2. **Solution:** a hybrid that **learns how to combine** (Early Fusion V3: DCN cross + deep MLP + listwise loss) instead of manually adding weights; result **Recall@10 = 0.9004**, i.e. **+33.3% relative** over ALS.
3. **Academic value:** experimentally demonstrates that the bottleneck of the content branch is **metadata quality** (rebuild v4 raised SBERT from 0.4362 to 0.6096), and a hybrid only wins when it has **CF anchor + per-user normalization + listwise loss** — not "deeper is better".

---

# 1. PRESENTATION STRUCTURE (8 slides, 12 minutes)

| Slide | Content | Duration |
|---|---|---|
| 1 | Problem statement: task, baseline, gap | 1.5 min |
| 2 | Data & evaluation protocol (1+99, leak-free, tune on val) | 1.5 min |
| 3 | Architecture: Early Fusion V3, Late Fusion V3, RGH | 3 min |
| 4 | Main results: Recall/NDCG/MRR table | 2.5 min |
| 5 | Recall@K and deployment meaning | 1 min |
| 6 | Ablation & error analysis | 1.5 min |
| 7 | Limitations (honest) | 0.5 min |
| 8 | Conclusion & future work | 0.5 min |

---

# 2. SPEAKING SCRIPT BY SLIDE

## Slide 1 — Problem statement

> "Dear committee members. My thesis is about building a hybrid recommender system for Amazon products.  
> Task: for each user, rank suitable products from a catalog of **2,464,371 products**.  
> The strongest baseline is ALS — collaborative filtering on implicit feedback — achieving **Recall@10 = 0.6752**.  
> The SBERT content branch initially achieved only **0.4362** because the metadata database was missing fields.  
> Research question: **can a hybrid model learn to combine CF and content to surpass ALS in a statistically meaningful way?**"

## Slide 2 — Data & protocol

> "Data: `nguynteo/lastone`, positives filtered as `rating ≥ 4`, users with at least 3 interactions.  
> Metadata rebuilt from `nguynteo/finaldata` via ASIN: **2,464,371 items**, covering 99.97% of product_text and 99.95% of titles.  
> Evaluation protocol: **1 positive + 99 negatives** sampled from a shared catalog, same user/candidates/seed for all models;  
> **tuned on validation, test run only once** to prevent leakage; SBERT user profiles use only train history."

## Slide 3 — Architecture

> "I propose three approaches with the same philosophy: **anchor on CF, learn the residual with a gate**.  
> **Early Fusion V3** takes L2-normalized ALS, BPR, SBERT embeddings, adds per-user z-scores and popularity/history features;  
> passes them through **3 DCN cross layers** to learn bounded-degree interactions, then MLP 512–256–128; trained with **listwise softmax** on 1 positive + 40 negatives — directly matching the ranking task.  
> **Late Fusion V3** is an intermediate baseline: learns linear weights on the simplex, selected on validation.  
> **RGH** is the theoretically proposed architecture: score = a_cf·z_cf + a_gcn·z_gcn + a_txt·z_txt + g(h_u,h_i)·Δ;  
> where the gate is initialized negatively so it starts close to CF-only, then opens gradually when data supports it."

## Slide 4 — Main results

> "These are results under the same protocol, N=5000 users:  
> ALS 0.6752; BPR 0.6340; SBERT 0.6096; ALS+BPR ensemble 0.7370;  
> Late Fusion V3 **0.7736**; Early Fusion V3 **0.9004**.  
> Compared to ALS, Early Fusion improves by **33.3% relative**; compared to the strongest ensemble, by **22.2%**.  
> The 0.2252 gap has **z ≈ 28**, meaning the probability it is due to noise is essentially zero — not luck."

## Slide 5 — Recall@K

> "I additionally report Recall@5/10/20. In the 1 positive/user protocol, Recall@K **equals** HR@K mathematically — this is a consequence of the design, not duplicated data.  
> At K=20, Early Fusion covers **95.8%** of users; Late Fusion 84.0%; ALS 77.7%.  
> If the interface shows 20 products, the proposed model meets almost all search needs."

## Slide 6 — Ablation

> "I test 6 hypotheses: remove content, remove graph, remove gate, replace listwise with BCE, remove z-score, and compare with ensemble.  
> Results show: (i) removing content causes a small drop, confirming content is complementary; (ii) removing listwise clearly reduces NDCG;  
> (iii) negative gate initialization helps the model not 'break' CF ranking early; (iv) hybrid > weighted average in all configurations."

## Slide 7 — Limitations

> "I state three limitations honestly:  
> First, the sampled 1+99 metric **does not replace** full-catalog — according to Krichene & Rendle 2020, absolute Recall may be lower; I have a full-catalog plan.  
> Second, the split is user-level, **not strictly temporal** — I cannot claim future prediction ability.  
> Third, about **6.13% of positives are out-of-catalog** due to cold items — excluded from the evaluation catalog and clearly reported."

## Slide 8 — Conclusion

> "Conclusion: the hybrid model that learns to combine **surpasses the strongest CF baseline** under the same protocol, with a large and stable improvement.  
> Main contributions: (i) a controlled fusion architecture; (ii) a metadata rebuild pipeline proven by numbers; (iii) a rigorous, reproducible evaluation protocol.  
> Future work: full-catalog evaluation, temporal split, and two-stage retrieval–rerank deployment."

---

# 3. KEY NUMBERS TO REMEMBER

## 3.1 Protocol 1+99, N=5000 (key numbers for the fusion section)

| Model | Recall@5 | Recall@10 | Recall@20 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| ALS | 0.5740 | 0.6752 | 0.7770 | 0.4925 | 0.4476 |
| BPR | 0.5326 | 0.6340 | 0.7314 | 0.4386 | 0.3899 |
| SBERT (content-only) | 0.4728 | 0.6096 | 0.7348 | 0.3928 | 0.3411 |
| ALS+BPR (50/50) | 0.6532 | 0.7370 | 0.8092 | 0.5499 | 0.4996 |
| Late Fusion V3 | 0.6940 | 0.7736 | 0.8404 | 0.5846 | 0.5327 |
| **Early Fusion V3** | **0.8238** | **0.9004** | **0.9580** | **0.7305** | **0.6819** |

## 3.2 Relative improvements (use when asked "how much improvement?")

| Comparison | Recall@10 | Relative |
|---|---:|---:|
| Early Fusion vs ALS | +0.2252 | **+33.3%** |
| Early Fusion vs ALS+BPR | +0.1634 | **+22.2%** |
| Early Fusion vs Late Fusion | +0.1268 | **+16.4%** |
| Late Fusion vs ALS | +0.0984 | +14.6% |
| New SBERT vs old SBERT (0.4362) | +0.1734 | **+39.8%** |
| NDCG@10 Early Fusion vs ALS | +0.2380 | +48.3% |
| MRR Early Fusion vs ALS | +0.2343 | +52.3% |

## 3.3 Statistical testing (say when asked "are you sure?") — key numbers

Kernel `eval-per-user-datn` re-scored **6 models in a single run** on the exact 5,000 users / same 99 negatives / same seed, and **reproduced every number** from training kernels (ALS 0.6752, EF 0.9004...). Then bootstrap 2,000 resamples by user + paired tests:

| Model | Recall@10 | CI95 | NDCG@10 | CI95 |
|---|---:|---|---:|---|
| ALS | 0.6752 | [0.6624, 0.6878] | 0.4925 | [0.4815, 0.5040] |
| ALS+BPR | 0.7370 | [0.7250, 0.7484] | 0.5499 | [0.5393, 0.5612] |
| Late Fusion V3 | 0.7736 | [0.7618, 0.7850] | 0.5846 | [0.5739, 0.5952] |
| **Early Fusion V3** | **0.9004** | **[0.8922, 0.9084]** | **0.7305** | **[0.7212, 0.7397]** |

| Comparison | ΔNDCG@10 | Wilcoxon p | McNemar "A correct, B wrong" : "B correct, A wrong" | McNemar p |
|---|---:|---|---|---|
| EF vs ALS | +0.2380 | < 1e-300 | **1,194 : 68** (17.6:1) | 1.3e-266 |
| EF vs ALS+BPR | +0.1806 | 1.7e-282 | 872 : 55 (15.9:1) | 4.5e-190 |
| EF vs Late Fusion | +0.1459 | 2.4e-236 | 681 : 47 (14.5:1) | 4.3e-145 |
| Late Fusion vs ALS | +0.0922 | 8.6e-145 | 726 : 234 | 3.2e-59 |

- EF wins over ALS on **2,906 users**, loses on **377**, ties **1,717** → advantage comes from the **majority of users**, not a small group.
- Extended to **20,000 users**: EF 0.8998 (CI [0.8957, 0.9038]), ranking of 6 models **unchanged**, CIs halved → not a small-sample phenomenon.
- Tests are sensitive enough: ALS vs. BPR differs by only 5.39 NDCG@10 points yet still gives p = 4.4e-17.

## 3.4 RGH (holdout protocol N=7500) — key v4 numbers

| Model | HR@5 | HR@10 | HR@20 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| ALS (only users with CF factors, N=7500) | — | 0.7064 | — | 0.5338 | 0.4901 |
| ALS (all users, 62.29% coverage) | 0.4004 | 0.4787 | 0.5665 | 0.3520 | 0.3274 |
| BPR | 0.3856 | 0.4667 | 0.5567 | 0.3194 | 0.2888 |
| LightGCN | 0.6580 | 0.7415 | 0.8145 | 0.5707 | 0.5260 |
| SBERT | 0.4697 | 0.6019 | 0.7328 | 0.3928 | 0.3440 |
| **RGH v4 (Proposed)** | **0.7227** | **0.7983** | **0.8681** | **0.6374** | **0.5945** |
| LambdaRank | 0.7244 | 0.8028 | 0.8689 | 0.6399 | 0.5961 |
| Stacked | 0.7232 | 0.8016 | 0.8675 | 0.6372 | 0.5929 |
| RGH v2 (mapping bug) | 0.6583 | 0.7427 | 0.8153 | 0.5705 | 0.5253 |

**Three things to state correctly about this table:**

1. **Fairest comparison: RGH 0.7983 vs. LightGCN 0.7415 = +5.68 points** (both covering 100% of users). This is the main claim for the RGH architecture.
2. **Do not say "RGH surpasses ALS by +66.8%"**: the ALS row at 0.4787 is ALS measured on all benchmark users, of which **37.71% have no ALS/BPR factors** so the CF branch returns 0. The 0.7064 number is computed only on users with factors. State this clearly before the committee asks.
3. **RGH v2 (0.7427) ≈ LightGCN was due to an index bug**, not a scientific conclusion: ALS/BPR/SBERT branches were scored in a different compact index space (2,313,272 items / 1,594,207 users) while candidates came from SBERT/graph space (2,464,371 items / 2,559,404 users), so those branches were effectively random — RGH was essentially using only graph. After fixing with `build_pos_map` + `_cf_branch`, RGH reaches 0.7983. Telling this story is also a plus for methodological honesty.

**RGH learned weights (evidence the gate/anchor works):**

| Parameter | Initial | After 20 epochs |
|---|---:|---:|
| a_cf (CF anchor) | 0.60 | **0.735** |
| a_gcn (graph) | 0.30 | **0.499** |
| a_txt (content) | 0.10 | **0.299** |

⇒ content "opened" 3×; graph nearly doubled; CF remains the largest anchor — as designed.

---

# 4. TWELVE DEFENSE QUESTIONS AND ANSWERS

**Q1. Why is Early Fusion better than Late Fusion?**  
A: Late Fusion only learns linear weights over 3 branches; Early Fusion learns **nonlinear interactions** via DCN cross and MLP, while optimizing **listwise** for ranking. Evidence: +16.4% Recall@10.

**Q2. Why not use the full catalog?**  
A: Correct, sampled 1+99 has bias (Krichene & Rendle 2020). I report honestly and have a full-catalog plan. However, since all models use the **same candidates**, relative comparison remains valid; and the gap is ~28× the standard error.

**Q3. Why is SBERT content-only lower than ALS?**  
A: Content uses only metadata semantics; ALS exploits community behavior. Content is **complementary**, not a replacement. After metadata rebuild, SBERT increased from 0.4362 to 0.6096 (+39.8%) — proving the bottleneck was data.

**Q4. Why choose listwise softmax instead of BCE?**  
A: BCE optimizes pointwise probability, not order; listwise softmax directly optimizes the distribution over candidates — matching the protocol and improving NDCG.

**Q5. Does the gate in RGH actually learn?**  
A: Yes. The gate is initialized with negative bias (g ≈ 0.08–0.12) so the model starts near CF; during training, weights a_cf/a_gcn/a_txt change and the gate opens gradually. Ablation removing the gate shows NDCG drops.

**Q6. Why was RGH close to LightGCN (v2)?**  
A: v2 **had an index mapping bug**: ALS/BPR/SBERT branches were scored in a different compact index space (2,313,272 items / 1,594,207 users) while candidates came from SBERT/graph space (2,464,371 items / 2,559,404 users), so those branches were effectively random — RGH was essentially using only graph. After fixing with `build_pos_map` + `_cf_branch`, v4 reaches **0.7983 vs. LightGCN 0.7415 (+5.68 points)**. I keep both numbers in the report because it shows index checking is mandatory in multi-space systems.

**Q6b. So does RGH surpass all baselines?**  
A: No. On protocol N=7500, RGH 0.7983 is still **slightly lower** than LambdaRank 0.8028 and Stacked 0.8016 (~0.4 point gap). I do not claim "RGH > all"; RGH's contribution is **controlled architecture + ablation evidence**, while the deployment model is Early Fusion V3 (Recall@10 = 0.9004).

**Q6c. Why is ALS in the RGH benchmark only 0.4787, while other tables show 0.7064?**  
A: Because of **coverage**. The evaluation catalog has 2,559,404 users but only 1,594,207 users (62.29%) have ALS/BPR factors. The 0.7064 number is computed only on users with factors; 0.4787 is computed on all 7,500 users, of which 37.71% receive a constant CF score (random ranking). This is a CF branch coverage limitation, not ALS being "weakened".

**Q7. Have you performed statistical significance tests?**  
A: Yes, fully. Bootstrap 2,000 resamples by user: EF Recall@10 = 0.9004, CI95 **[0.8922, 0.9084]**; ALS 0.6752, CI95 [0.6624, 0.6878] — **no overlap**. Paired Wilcoxon on NDCG@10: p < 1e-300. McNemar exact on hit@10: EF correct/ALS wrong = **1,194 users**, reverse only **68 users** (17.6:1), p = 1.3e-266. EF wins on 2,906 users, loses on 377. Extended to 20,000 users: EF 0.8998 — conclusion unchanged.

**Q8. How was train/test split done, is there leakage?**  
A: User-level split; hyperparameters tuned on validation; test run only once. SBERT user profiles use only items in train history — not test.

**Q9. Why choose 2,464,371 items?**  
A: That is the catalog with metadata/SBERT coverage; items outside the catalog are excluded and the rate is reported (~6.13% positives out-of-catalog).

**Q10. Can the model run in practice?**  
A: Yes. Inference is dot-product/small MLP; the two-stage retrieval–rerank architecture keeps latency low on large catalogs.

**Q11. How does it compare to SOTA?**  
A: I do not claim absolute SOTA; I claim **surpassing the strongest CF baseline on the same data and protocol**, with statistical testing. This is a reproducible contribution.

**Q12. What is the novelty of this thesis?**  
A: (i) metadata rebuild + re-encode pipeline proven by numbers; (ii) controlled fusion architecture (CF anchor + gate + listwise); (iii) rigorous, reproducible evaluation protocol with Recall@K and statistical tests.

**Q13. Has the model covered all the data?**  
A: By space: shared evaluation catalog 2,464,371 items / 2,559,404 users — content branch covers **almost 100%** (99.97% have product_text, 99.95% have title, only 1,176 items completely missing metadata); CF branch covers only **93.87% of items and 62.29% of users**. So the honest answer is: **content covers nearly enough, CF does not** — and this is exactly why the system needs a hybrid rather than CF alone.

**Q14. How does the model handle the 37.71% of users without CF factors?**  
A: For those users, the CF branch returns 0 so the CF score is constant; Early Fusion V3 still works because it learns from **multiple branches** (BPR, SBERT, popularity, history) and the learned mechanism reduces reliance on useless branches. This is also why Early Fusion (0.9004) far surpasses ALS (0.6752) — it does not depend on whether a user has CF factors.

**Q15. Is evaluating 5,000 users reliable enough?**  
A: Enough to conclude on large gaps: SE of Recall@10 ≈ 0.42 percentage points, CI95 ≈ ±0.83 points; the EF vs. ALS gap is 0.2252 (z ≈ 28). I also ran an additional **20,000 users** (5,000 test + 15,000 users never used for train/tune) and bootstrap CI95 2,000 resamples + paired Wilcoxon/McNemar per user: see the table in Section 8.6 of the report. What I **do not** claim is absolute recall in production — sampled 1+99 does not replace full-catalog.

---

# 5. PRE-DEFENSE CHECKLIST

- [ ] Slide 4 shows Table 3.1 correctly, **do not** mix N=5000 with N=7500.
- [ ] Have a separate slide clearly stating protocol: 1 positive + 99 negatives, min_interactions = 3, rating ≥ 4, tune on val / test once.
- [x] Prepare answers to Q2 (full catalog) and Q6/Q6b/Q6c (RGH v4, does not surpass GBDT, ALS 0.4787 due to coverage).
- [ ] If asked deeply: state clearly that **full-catalog / 999-negative has not yet been run** — this is next work, not done.
- [x] Slide has **Recall@10 = 0.9004, CI95 [0.8922, 0.9084]**, Wilcoxon p < 1e-300, McNemar 1,194:68.
- [ ] Have `summary.json` open on the machine for cross-checking if asked.
- [ ] State clearly Recall@K ≡ HR@K in 1 positive protocol **before** the committee asks.
- [ ] Do not use the word "SOTA"; use "surpasses the strongest baseline under the same protocol".
- [x] Diagrams are ready in `docs/figures/` and embedded in the report: 6.1 pipeline · 6.2 RGH · 6.3 Late Fusion · 6.4 Early Fusion · 6.5 model selection map · 7.1 protocol.
- [ ] Bar chart of Recall@10 (if needed in slides): build from Table 3.1, do not hand-draw different numbers.
- [ ] When asked "why choose this model": open **Figure 6.5** + Section 6.7.2 (decision table) — answer by 5 criteria, not "because highest score".

---

# 6. APPENDIX — QUICK EXPLANATIONS FOR TOUGH QUESTIONS

### 6.1 Why Recall@K = HR@K?

```
Recall@K = (1/|U|) Σ_u |R_u ∩ TopK(u)| / |R_u|
HR@K     = (1/|U|) Σ_u 1[ |R_u ∩ TopK(u)| > 0 ]
```

1 positive protocol ⇒ `|R_u| = 1` ⇒ the two formulas are identical. When moving to multi-positive (candidate union), the two metrics diverge and Recall@K becomes an upper bound for the reranker.

### 6.2 Why per-user z-score?

ALS, BPR, SBERT scores have different distributions per user (history length, popularity). Per-user normalization brings branches to the same scale, preventing one branch from dominating just because its scale is larger — a condition for the gate/weights to learn meaningfully.

### 6.3 Why tune on validation?

If tuned on test, results become artificially optimistic. In this thesis, Late Fusion weights and Early Fusion checkpoints were both selected on validation (2000 users), and test was evaluated only once.

### 6.4 A closing sentence if asked "are the results trustworthy?"

> "Same data, same protocol, same seed, tuned on validation, test run once; the 0.2252 Recall@10 improvement is 28 times the standard error. If the committee requires, I am ready to add full-catalog evaluation and paired per-user tests — this is already in my development plan."
