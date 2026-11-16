# Task 3 — Model Refinement & Multimodal Integration: LDA and FinBERT for next-day USD/IDR direction
*DRAFT for review. All numbers are from `outputs/metrics/` (run of `python -m src.ablation`).*

## 1. Introduction and Task 2 summary
**Question.** Can interpretable geopolitical topics (LDA) and contextual FinBERT headline embeddings improve
next-trading-day USD/IDR directional forecasts over the price-only and basic-NLP baselines from Task 2?

Task 2 predicted `y_t = 1[return_{t+1} > 0]` (ties → 0) on 1,181 JISDOR trading days with a chronological
train/validation/test split of 825/176/178 days (test 2025-11-26 → 2026-08-31, 1-day purge at each boundary), using
regularised logistic regression on price indicators (B2), plus news counts, Loughran–McDonald tone and TF-IDF/SVD (M4).
Task 2 reference results: B2 accuracy 0.545 / macro-F1 0.470; M4 0.500 / 0.488; McNemar p = 0.358 — no evidence that
news helped. Task 2's text features were keyword counts, a 10-K-oriented dictionary and a linear bag-of-words projection;
none models word context. Task 3 tests whether (i) latent topics and (ii) a finance-domain contextual encoder do better,
changing *only the text representation* (same target, rows, split, classifier family).
We re-ran Task 2's own code and obtained predictions identical to its committed test predictions (0 disagreements).

## 2. Feature extraction
**LDA.** Headlines (CNBC prefixes stripped) → word counts (English stop-words, min_df 5, max_df 0.5) → LDA with K = 6
topics: each document is a mixture θ over topics, each topic a distribution φ over words, learned by variational Bayes
without labels. Vectorizer and LDA are fitted only on headlines in the training window; later headlines are transformed.
A daily feature is the mean of that day's headline topic probabilities (`lda_topic_k_mean`, sums to 1).
**FinBERT.** `ProsusAI/finbert`, frozen (eval mode, no gradients, no fine-tuning), tokenised to ≤64 tokens (none truncated;
mean 19.7 tokens). With last hidden states h_t and attention mask m_t the headline embedding is
e = Σ_t m_t h_t / Σ_t m_t (768-d). **Aggregation.** Headlines are attached to market days by Task 1's `effective_trade_date`;
the daily embedding is the mean over that day's headlines, then PCA to 16 components fitted on training-window days only.
No-news days (17 in the sample) stay in the table with neutral text features (uniform 1/K topic mix; PCA score 0),
`log_news_count = 0` and `has_news = 0`. Optional trailing 3-trading-day mean (day t and two prior days) was examined only as a sensitivity.

## 3. Multimodal architecture
![Early-fusion architecture](../outputs/figures/architecture_early_fusion.svg)
*Figure 1. Early fusion: daily text features (LDA topic means and/or FinBERT-PCA) are concatenated with the Task 2 price
indicators and passed to one L2-regularised logistic regression (median imputer → standardiser → LR), with C ∈ {0.01, 0.1, 1, 10}
chosen on the validation period; the chosen model is refit on train+validation (all text transforms refit on that window)
and scored once on the test period.*

Variants: **A** price only (13 features); **B** Task 2's M4 feature set (56); **C1** price + volume + LDA (21);
**C2** price + volume + FinBERT-PCA16 (31); **C3** price + volume + LDA + first 8 PCA components (29).
"Volume" = `log_news_count`, `has_news`. The split is Task 2's, verified day-by-day; no random split; no fitting on validation/test data
(asserted in code and unit tests).

## 4. Ablation results (test period, 178 identical days; majority-class accuracy 0.579)
| Model | Val acc | **Test acc** | Macro-F1 | Prec(up) | Rec(up) | Bal. acc | MCC |
|---|--:|--:|--:|--:|--:|--:|--:|
| A price only | 0.557 | **0.556** | 0.483 | 0.585 | 0.806 | 0.510 | +0.024 |
| B Task 2 features | 0.557 | **0.500** | 0.488 | 0.569 | 0.563 | 0.488 | −0.024 |
| C1 + LDA | 0.562 | **0.494** | 0.475 | 0.560 | 0.592 | 0.476 | −0.048 |
| C2 + FinBERT | 0.511 | **0.517** | 0.488 | 0.573 | 0.650 | 0.492 | −0.017 |
| C3 + LDA + FinBERT | 0.534 | **0.528** | 0.484 | 0.575 | 0.709 | 0.494 | −0.012 |

Paired differences in accuracy on the same days (95% moving-block bootstrap CI; McNemar p):
C1−A −0.062 [−0.129, 0.006], p = 0.091; C2−A −0.039 [−0.101, 0.028], p = 0.349; C3−A −0.028 [−0.096, 0.039], p = 0.511;
C1−B −0.006 [−0.079, 0.062], p = 1.00; C2−B +0.017 [−0.067, 0.101], p = 0.79; C3−B +0.028 [−0.062, 0.118], p = 0.61.

**Reading.** No text variant beat the price-only model on accuracy; against B the point differences are small and of mixed sign
(C1 −0.006, C2 +0.017, C3 +0.028) with intervals that comfortably include zero. Macro-F1 is essentially flat (0.475–0.488),
MCC is at or below zero for every text model, and all models fall below the majority-class accuracy of 0.579; the price-only model
reaches its accuracy mostly by predicting "up" (recall 0.81). We therefore do **not** claim any predictive superiority.
With 178 days a one-day change is 0.56 pp and CIs are about ±7–9 pp, so this experiment cannot rank these models.
*Sensitivities (not used for selection):* a trailing 3-day mean made C2 the only variant above A numerically (0.567, macro-F1 0.514,
MCC +0.065) but the gain over A is +0.011 (p = 0.87) and it is one of eight variants examined, so it is a hypothesis, not a finding.
LDA topic count 4/6/8 differed by 1–2 validation days (validation only; K = 6 kept).

## 5. Exploratory analysis and limitations
**Topics (post-hoc names).** From top words and headlines: T0 Russia–Ukraine / war–sanctions; T1 oil, Middle East and market closes;
T2 Trump tariffs and stock-picking commentary; T3 Fed and central-bank rate policy; T4 Trump tariffs / China trade; T5 inflation data,
Treasury yields. Topics are broader than the six keyword categories and overlap (T2 and T4 both tariff-heavy), which is typical of
short headlines. Prevalence over time: `outputs/figures/lda_topic_prevalence.png`.
**Embeddings.** The 2-D PCA of FinBERT headline embeddings (`finbert_embedding_pca.png`; high-move = |return| ≥ training Q3 = 0.336%)
shows no visible separation between high- and low-move days; this is descriptive only.
**Importance.** Largest coefficients in C1–C3 are mostly price terms (`ma_distance_20` negative, i.e. mean reversion) plus a few
FinBERT components (`finbert_pca_16/10/06/02`) and `lda_topic_5`; PCA components are latent directions, not geopolitical concepts,
and non-zero weights are not evidence of signal given the test result.
**Errors.** On the test days C3 was right where A was wrong on 16 days and wrong where A was right on 21 (C1: 12/23; C2: 17/24);
`outputs/examples/discordant_dates.csv` lists these with probabilities, dominant topic and headlines. These show co-occurrence
of news and outcomes, not causation.
**Limitations.** (1) Test-period reuse: Task 2 already evaluated on these 178 days, so Task 3 is not unseen-data evidence for the
programme, and any apparent gain would be exposed to repeated-test adaptation; hyper-parameters, K, PCA size and window were fixed
before/without test results. (2) Small sample (825 training days), single split, single LDA seed. (3) Headlines only; CNBC is
US-centric; FinBERT was not adapted to Indonesia-specific drivers. (4) Six comparisons per reference without multiplicity correction.
(5) Zero-return target sensitivity not run.
**Conclusion.** On this data, neither LDA topics nor frozen FinBERT embeddings gave a demonstrable improvement in next-day USD/IDR
direction over price-only or Task 2 basic-NLP baselines; the result is consistent with Task 2's negative finding, and is inconclusive
rather than a proof of no signal.
