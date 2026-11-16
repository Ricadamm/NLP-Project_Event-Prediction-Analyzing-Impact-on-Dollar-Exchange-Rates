# 01 — Task 3 Methodology

Research question: *can interpretable geopolitical topics (LDA) and contextual FinBERT headline embeddings improve next-trading-day USD/IDR direction forecasting compared with the price-only (A) and basic-NLP (B) baselines?*

Only the **text representation** changes between variants. The target, calendar, split, classifier family, tuning grid, selection rule, refit rule and test dates are all held fixed at Task 2's values.

## 1. Fixed experimental setup (inherited from Task 2)

| Item | Value | Source |
|---|---|---|
| Target | `y_t = 1 if return_pct_(t+1) > 0 else 0`; zero-return next days are class 0 | `src/modeling/dataset.py::build_price_features` |
| Calendar | 1,202 JISDOR trading days; 20-day warm-up and the final day (no t+1) dropped → 1,181 modeling rows | same |
| Split | chronological 70/15/15 by index, 1-day purge at each boundary: train 825 (2021-09-29 → 2025-02-24), validation 176 (2025-02-26 → 2025-11-24), test 178 (2025-11-26 → 2026-08-31); purged 2025-02-25 and 2025-11-25 | `compute_split_bounds`, verified against `data/splits/*.csv` |
| Financial features | 13 columns: `ret_lag_0..4`, `momentum_5`, `momentum_20`, `volatility_20`, `ma_distance_20`, `dow_1..4` | `price_feature_columns` |
| Classifier | median imputer → StandardScaler → LogisticRegression(max_iter = 2000, random_state = 42) | Task 2 used scaler → logreg; the imputer is a no-op on these complete features (A and B reproduce Task 2 exactly) |
| Grid | `C ∈ {0.01, 0.1, 1, 10}` × `penalty ∈ {l2 (lbfgs), l1 (liblinear)}` × `class_weight ∈ {None, balanced}` = 16 configs | recovered `config/task2.yaml` |
| Selection | max (validation accuracy, validation macro-F1), first-found wins ties | `src/modeling/train.py::tune_model` |
| Final model | refit on train + validation; text representation refit on the train + validation window; predict the 178 test days once | `refit_and_predict_test` |
| Config | `task3_review/config/task2_recovered_from_git.yaml` (verbatim copy of the deleted `config/task2.yaml`) | audit §6 |

## 2. Method 1 — LDA topic modeling

**Intuition.** LDA treats each headline as a mixture of *K* latent topics and each topic as a distribution over words. It is fitted by variational Bayes (`learning_method="batch"`) so that the word counts of each headline are explained by a few topics. The outputs are a headline × topic probability matrix θ (rows sum to 1) and topic × word weights β. LDA is non-contextual (bag of words), but its parameters can be read directly.

**Implementation** (`src/lda_topics.py`):

- Input text: Task 2's `normalized_title` (CNBC prefixes such as "CNBC Daily Open:" stripped).
- `CountVectorizer(lowercase, stop_words="english", token_pattern=alphabetic ≥2 chars, min_df=5, max_df=0.5, max_features=5000)`. Numbers are excluded so dates and figures do not form topics.
- `LatentDirichletAllocation(n_components=6, learning_method="batch", max_iter=50, random_state=42)`, with default symmetric priors (1/K).
- **Fit set:** headlines with `effective_trade_date ≤ fit_end_date`. That is ≤ 2025-02-24 (6,706 headlines, 1,828-word vocabulary) for tuning, and ≤ 2025-11-24 (9,090 headlines, 2,306 words) for the final model. Validation and test headlines are only *transformed*.
- Per headline: 6 topic probabilities, dominant topic, entropy.
- K = 6 is pre-specified and **not tuned**. K ∈ {4, 6, 8} is compared on validation only, as a sensitivity check (§7).
- The six learned topics are *not* forced to match the six keyword categories. Topic names are post-hoc labels assigned from top words and representative headlines before the experiment was run, without using any label or return.

## 3. Method 2 — FinBERT contextual embeddings

**Implementation** (`src/finbert_embeddings.py`):

| Item | Value |
|---|---|
| Model | `ProsusAI/finbert`, revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`, loaded with `AutoModel` (BERT encoder; the sentiment head is unused) |
| Tokenizer | `BertTokenizerFast` (uncased WordPiece), `padding=True`, `truncation=True`, `max_length=64` |
| Truncation | token lengths: mean 19.7, p95 27, max 39 → **0 of 10,997 headlines truncated** |
| Inference | `model.eval()`, `torch.inference_mode()`, all `requires_grad=False`; CPU (Apple M4), batch size 16; 68 s for all headlines; `--device auto` enables CUDA/MPS |
| Pooling | attention-mask-aware mean over the last hidden layer: `e_i = Σ_t m_it·h_it / Σ_t m_it` ([CLS]/[SEP] included, padding excluded) |
| Output | 768-d float32 per headline, cached in `task3_review/cache/` with a fingerprint over the texts, model and max_length |
| Fine-tuning | none |

FinBERT's weights are **fixed pretrained knowledge** learned by its authors on external financial text, so they are not fitted to this dataset. The only part fitted to this dataset is the daily PCA (§4), which respects the fit window. One caveat: we cannot rule out that FinBERT's pre-training corpus overlaps with financial news of earlier years. It cannot contain our 2025–2026 test headlines, because the checkpoint predates them.

## 4. Temporal aggregation (`src/daily_aggregation.py`)

- **Association:** `effective_trade_date` from Task 1 (15:00 WIB cutoff, weekend/holiday roll-forward). Calendar dates are never used. Every headline date is on the JISDOR calendar (asserted).
- **LDA:** arithmetic daily mean of θ → `lda_topic_0..5`.
- **FinBERT:** arithmetic daily mean of headline embeddings → PCA(16). PCA is fitted only on news days ≤ `fit_end_date` (831 days for tuning, 1,008 for the final fit), with whitening off. 16 components explain 62.6 % of daily-embedding variance in the final fit. The full 16 components were valid, so no adjustment was needed.
- **No-news days** (17 calendar days; 13 train, 0 validation, 2 test rows): the row is kept, and `log_news_count = 0` and `has_news = 0` are set. Topic shares are set to uniform 1/K, and PCA scores to 0 (= the fit-window mean embedding).
- **Counts:** the Task 3 per-day article counts are asserted equal to Task 1's `news_count` on every date.
- **Trailing window:** a 3-trading-day trailing mean over rows t−2..t of the JISDOR calendar (right-aligned, `min_periods = 1`) for the LDA and FinBERT columns. `has_news` and `log_news_count` stay same-day. The window ∈ {same-day, 3-day} is treated as one extra validation hyperparameter for C1–C3.

## 5. Early fusion and ablation (`src/early_fusion.py`, `src/ablation.py`)

`X_combined = [X_financial (13), X_text, log_news_count, has_news]` → imputer → scaler → logistic regression.

| ID | Features | # features | Validation grid |
|---|---|--:|--:|
| A | financial only (= Task 2 B2) | 13 | 16 |
| B | financial + counts + LM tone + TF-IDF/SVD (= Task 2 M4, Task 2 code reused) | 56 (svd_k = 20 chosen) | 48 (svd_k ∈ {10, 20, 50}) |
| C1 | financial + 6 LDA topic means + 2 news-volume | 21 | 32 (× window) |
| C2 | financial + 16 FinBERT PCA + 2 news-volume | 31 | 32 |
| C3 | financial + 6 LDA + 16 FinBERT PCA + 2 news-volume | 37 | 32 |

C1–C3 contain `log_news_count` and `has_news`, as the specification requires ("retain article counts"). C-vs-A therefore measures *text representation + news volume*. Task 2's M1 (counts only) did not beat B2, so news volume alone is not a plausible source of a gain.

## 6. Leakage controls (asserted in code; results in `outputs/metrics/task3_results.json → leakage_checks`)

| # | Requirement | Enforcement |
|---|---|---|
| 1 | No random split | Task 2 index split reused; assertion that indices are monotone |
| 2 | No duplicate date across splits | assertion |
| 3 | Boundary purge preserved | assertion that the index gap = 2 at both boundaries; test checks that exactly one calendar day is purged |
| 4 | No same-day/future target as predictor | `y`, `next_return_pct` asserted absent from every feature list; test checks `next_return_pct` = calendar return at t+1 |
| 5–6 | CountVectorizer and LDA fit only on fit-window headlines | `fit_mask` by date; assertion on maximum fitted date; unit test with a "future-only" word |
| 7 | PCA not fit on validation/test | fit dates ≤ `fit_end_date`; assertion; unit test with extreme future values |
| 8 | Scaler and imputer not fit on test | pipeline fit on `fit_idx` only; assertion `n_samples_seen_ == len(train+val)` and fit/test disjointness |
| 9 | FinBERT frozen | eval mode, inference mode, no grad; no optimizer anywhere |
| 10 | No forward-looking news | Task 1 `effective_trade_date` (≤ 15:00 WIB on t, or rolled forward) |
| 11 | Daily aggregates use only date-t headlines | groupby on `effective_trade_date`; counts reconcile with Task 1 |
| 12 | Same observations across the ablation | all variants predict the same 178 dates; the output has a single `date` column |
| 13 | Topic interpretation uses no labels | names assigned from words and headlines only, before the run |

A further caveat: the final text representation is refit on train + validation. Test-period headlines are transformed by a topic model that has never seen them, which is exactly why the Iran-war headlines of 2026 have no topic of their own (see the report, §5).

## 7. Evaluation (`src/evaluation.py`)

- Metrics: directional accuracy (primary), macro-F1, precision/recall (up class and macro), balanced accuracy, MCC, confusion matrix. Accuracy and macro-F1 95 % CIs come from a moving-block bootstrap (block 5, 1,000 resamples, seed 42), as in Task 2.
- Paired comparisons of each C variant vs A and vs B, all on the same test days: McNemar (statsmodels; exact when discordant pairs < 25, else χ² with continuity correction), and the accuracy difference with (i) a normal-approximation CI on the paired per-day differences and (ii) a paired block-bootstrap CI. A Holm adjustment is applied over the 6 C-comparisons.
- **Repeated-test caveat:** the Task 2 test period has already been inspected, so it is not genuinely unseen for the research programme as a whole. Nothing in Task 3 (K, PCA dimension, window, grid) was chosen using test results; all choices were pre-specified or selected on validation. Readers should still discount small test differences for repeated-test adaptation.
