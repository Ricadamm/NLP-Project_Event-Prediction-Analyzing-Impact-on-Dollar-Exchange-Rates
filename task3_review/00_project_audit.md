# 00 — Project Audit (Phase 1, before any Task 3 implementation)

**Audited snapshot:** fresh clone of `Ricadamm/NLP-Project_Event-Prediction-Analyzing-Impact-on-Dollar-Exchange-Rates`, `main` at commit `104eb3f` ("Update README.md", 2026-09-29). This is the same HEAD as the local copy in `Task#3GroupProject/`. No repository file was modified; everything Task 3 lives under `task3_review/`.

---

## 1. What Task 1 produced

| Output | Content | Verified |
|---|---|---|
| `data/processed/cnbc_headlines_aligned.csv` | 10,997 CNBC headlines with `published_at_wib`, `effective_trade_date`, `matched_categories`, and the JISDOR return of that trading day | 10,997 rows; 1,185 distinct trade dates; **every** `effective_trade_date` is a real JISDOR date |
| `data/processed/cnbc_jisdor_daily.csv` | JISDOR master calendar (1,202 trading days, 2021-09-01 → 2026-09-01) with daily news / category counts | 13 zero-return days; 17 days with no qualifying headline |
| `data/raw/Informasi Kurs Jisdor.xlsx`, `data/raw/cnbc_article.gz` | Raw JISDOR workbook and the 120,034 discovered CNBC URLs | present |

**Alignment rule (Task 1, reused unchanged):** a headline published before the 15:00 WIB cutoff on a JISDOR day is assigned to that day; later headlines, weekend headlines and headlines on non-JISDOR days roll forward to the next trading day. Distribution of `alignment_reason`: after_cutoff_next_trade_day 4,608; same_day_before_cutoff 4,501; non_jisdor_day_next_trade_day 983; weekend_next_trade_day 905.

Categories (`armed_conflict`, `sanctions`, `trade_conflict`, `energy_geopolitics`, `political_instability`, `monetary_geoeconomic`) are **keyword-retrieval labels**, not annotations. Only headlines (no article bodies) exist.

## 2. What Task 2 implemented

- `src/features/build_daily_features.py` + `lm_sentiment.py` + `text_preprocess.py`: per-headline category flags and Loughran-McDonald (LM) tone → `data/interim/features/cnbc_headline_features.csv` (includes `normalized_title`, i.e. the title with CNBC prefixes such as "CNBC Daily Open:" stripped) and daily aggregates → `data/processed/nlp_daily_features.csv`.
- `src/features/tfidf_features.py`: TF-IDF (1–2-grams, min_df 5, max_df 0.5, ≤5,000 features, English stop words) + TruncatedSVD, **fit only on headlines with `effective_trade_date <= fit_end_date`** (`fit_mask`), daily mean of SVD components.
- `src/modeling/dataset.py`: price features, target and the chronological split.
  - Price features (all known at t): `ret_lag_0..4`, `momentum_5`, `momentum_20`, `volatility_20`, `ma_distance_20`, `dow_1..dow_4` (13 columns). 20-day warm-up dropped.
  - **Target:** `y_t = 1 if return_pct_(t+1) > 0 else 0`. Zero-return next days are therefore class 0 (13 such days in the calendar; 7 train / 2 validation / 4 test rows). Task 3 keeps this policy.
  - **Split:** chronological 70/15/15 by index with `purge_days = 1` at each boundary.
- `src/modeling/train.py`: logistic regression (StandardScaler → LogisticRegression) tuned on validation over `C ∈ {0.01, 0.1, 1, 10}` × `penalty ∈ {l2, l1}` × `class_weight ∈ {None, balanced}` (+ `svd_k ∈ {10, 20, 50}` for TF-IDF models); selection key = (val accuracy, val macro-F1); winner refit on train+validation (text representation refit on the train+validation window too), predicted once on test.
- `src/modeling/evaluate.py`: accuracy, macro-F1, balanced accuracy, MCC, confusion matrix, McNemar (statsmodels), moving-block bootstrap CI (block 5, 1,000 resamples, seed 42), monthly walk-forward check.
- `src/pipeline/run_task2.py`: orchestrator with built-in leakage checks.

## 3. Features and models Task 2 used

| ID | Model | Features |
|---|---|---|
| B0 | majority class | — |
| B1 | persistence | tomorrow = today's direction |
| B2 | logistic regression | 13 price features |
| M1 | logistic regression | price + 7 log news counts |
| M2 | logistic regression | price + 16 LM tone features |
| M3 | logistic regression | price + TF-IDF/SVD (k tuned) |
| M4 | logistic regression | price + counts + LM + TF-IDF/SVD |

Best configs (from `reports/task2_results.json`): **B2** C=1, L1, no class weight (val acc 0.574). **M4** C=0.1, L2, no class weight, svd_k=20 (val acc 0.557).

## 4. Task 2 performance and limitations

Test set (178 days, 2025-11-26 → 2026-08-31), exact values from `reports/task2_results.json`:

| Model | Accuracy | Macro-F1 | Balanced acc. | MCC | Confusion [[TN,FP],[FN,TP]] |
|---|--:|--:|--:|--:|---|
| B0 | 0.5787 | 0.3665 | 0.5000 | 0.000 | [[0,75],[0,103]] |
| B1 | 0.5449 | 0.5325 | 0.5325 | 0.065 | [[34,41],[40,63]] |
| **B2** | **0.5449** | **0.4698** | 0.4981 | −0.005 | [[15,60],[21,82]] |
| M1 | 0.5112 | 0.4997 | 0.4997 | −0.001 | [[32,43],[44,59]] |
| M2 | 0.4719 | 0.4713 | 0.4784 | −0.043 | [[39,36],[58,45]] |
| M3 | 0.5225 | 0.4760 | 0.4877 | −0.027 | [[20,55],[30,73]] |
| **M4** | **0.5000** | **0.4882** | 0.4882 | −0.024 | [[31,44],[45,58]] |

McNemar M4 vs B2: p = 0.358. Walk-forward (48 months): B2 mean 0.558, M4 mean 0.534. Verdict: *no evidence of added value*.

Limitations noted by Task 2 and confirmed here: headline-only text; LM dictionary built for 10-K filings (≈53 % headline coverage); US outlet with thin Indonesia coverage; strong category drift (trade conflict ≈6 % of train headlines vs ≈72 % of validation headlines); the 15:00 WIB cutoff is an assumption; the test set's 57.9 % up-day share inflates the majority baseline; every Task 2 model has MCC ≈ 0 on test.

### Reproduction check (performed in this audit)

Using the committed code (`build_modeling_table`, `tune_model`, `refit_and_predict_test`) and the config recovered from git (see §6), **B2 and M4 reproduce exactly**: identical best configs, identical 178 test predictions, probability differences ≤ 6e-17, identical McNemar p = 0.3580. Task 3's variants A and B are therefore **newly measured** values, which happen to equal the Task 2 reference results.

The rebuilt modeling table also matches the committed `data/splits/*.csv` (same dates; max absolute numeric difference 4.4e-16).

| Split | Rows | Date range | Next-day-up share |
|---|--:|---|--:|
| Train | 825 | 2021-09-29 → 2025-02-24 | 0.5576 |
| Validation | 176 | 2025-02-26 → 2025-11-24 | 0.5170 |
| Test | 178 | 2025-11-26 → 2026-08-31 | 0.5787 |

Purged boundary dates: 2025-02-25 and 2025-11-25. No duplicated dates; `y == (next_return_pct > 0)` holds in every split.

## 5. Reusable source files and functions

| Reused as-is (imported, not copied) | Purpose in Task 3 |
|---|---|
| `src.modeling.dataset.build_modeling_table`, `price_feature_columns`, `count_feature_columns`, `lm_feature_columns` | Exact modeling table, target, split indices, financial feature list |
| `src.modeling.train.attach_tfidf_svd`, `model_feature_columns`, `logistic_grid` | Variant B (= M4) TF-IDF/SVD block and the shared logistic grid |
| `src.modeling.evaluate.classification_metrics`, `mcnemar_test`, `block_bootstrap_ci` | Metrics and significance tests (same implementation as Task 2) |
| `data/interim/features/cnbc_headline_features.csv` (`normalized_title`, `effective_trade_date`) | Text input for LDA and FinBERT (same cleaned text TF-IDF used) |

## 6. Missing files, dependencies and model resources

| Item | Status | Handling in Task 3 |
|---|---|---|
| `config/task2.yaml` (referenced as the default path in `dataset.py`, `train.py`, `build_daily_features.py`, `run_task2.py`) | **Missing.** Deleted in commit `d85054c` ("Delete config directory"). | Recovered **verbatim** from git history (`git show d85054c^:config/task2.yaml`) into `task3_review/config/task2_recovered_from_git.yaml`. Nothing was reconstructed or guessed. Reproduction of B2/M4 confirms it is the config used to produce the committed results. |
| `config/geopolitical_topics.yaml`, `config/cnbc.yaml`, `config/gdelt.yaml` | Missing (same commit). | Not needed by Task 3 (categories are already in the committed data). |
| `data/external/Loughran-McDonald_MasterDictionary_1993-2025.csv` | **Missing** (deleted in commit `a00a34c`). | `python -m src.pipeline.run_task2` and `build_daily_features` **cannot run end-to-end** without it. Task 3 does not recompute LM tone; it reuses the committed `nlp_daily_features.csv` / split columns, which is what `build_modeling_table` reads anyway. |
| `docs/task2_plan.md` (cited by README and code comments) | Missing (deleted in commit `1462a99`). | Not needed; noted so the README links can be fixed later. |
| `torch`, `transformers` | Not in `requirements.txt`, not installed in system Python 3.9. | Installed only into an isolated, git-ignored `task3_review/.venv`; listed in `task3_review/requirements_task3.txt`. |
| `ProsusAI/finbert` weights | Not in the repo (and must not be). | Downloaded at run time into the standard Hugging Face cache (`~/.cache/huggingface`), outside the repository. |
| Task 2 unit tests | None exist (README states this). Existing suite: 259 passed, 8 failed — the 8 failures are the documented legacy GDELT cleaner tests in `tests/test_news_cleaning.py`. | Task 3 adds its own tests under `task3_review/tests/`. |

Minor inconsistency found: the recovered config's `decision_rule` text says "the best NLP model (M1–M4)", whereas `run_task2.py` implements the primary comparison as **M4 vs B2**. Task 3 follows the code (and reports both A and B comparisons).

## 7. What Task 3 adds and why

1. **LDA topic proportions** (CountVectorizer + LatentDirichletAllocation, K = 6, fit on fit-window headlines only): an interpretable, non-contextual representation that can discover themes not captured by the six keyword categories.
2. **FinBERT contextual embeddings** (`ProsusAI/finbert`, frozen, masked mean pooling, 768-d) → daily mean → PCA(16) fit on the fit window only: a contextual, finance-domain representation.
3. **Daily aggregation on the JISDOR master calendar** with an explicit `has_news` indicator and a neutral fill for no-news days, plus one optional 3-trading-day trailing mean selected on validation.
4. **Early fusion** `[X_financial, X_text]` → impute → standardize → regularized logistic regression, using the **same grid, selection rule, refit rule and test dates as Task 2**.
5. **Ablation A / B / C1 / C2 / C3**, with paired McNemar tests and paired block-bootstrap CIs for accuracy differences.
6. **Interpretability**: topic words and representative headlines, topic prevalence over time, PCA view of headline embeddings, standardized coefficients, and paired error analysis.

Why: Task 2's text features were bag-of-words or dictionary based. Task 3 tests whether a richer *representation* changes the conclusion, while holding the target, calendar, split, classifier family and evaluation protocol fixed, so any difference can be attributed to the text features.
