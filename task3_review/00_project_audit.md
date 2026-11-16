# 00 — Project Audit (Phase 1, completed before any implementation)

## 0. Where Task 2 actually lives

The local checkout (`task1-data-pipeline`) contains **no Task 2 files and no CNBC data**. They exist only on the
GitHub branch **`javier-headline-modelling`** (other branches: `task2-cnbc-headline-modeling`,
`assignment2-modeling`, `task1-cnbc-pipeline`, `main`, `task1-data-pipeline`, none of which has the complete Task 2
deliverables the brief lists).

I read that branch through a **read-only snapshot** (zip download into a temporary scratch directory — no `git fetch`,
`checkout`, or any other Git operation, and nothing written into your working tree outside `task3_review/`).
Every statement below refers to that branch. The Task 3 code takes the Task 2 root as a parameter
(`TASK2_ROOT`), so you can point it at a normal checkout of that branch later.

## 1. What Task 1 produced

| Artifact | Content |
|---|---|
| `data/processed/cnbc_headlines_aligned.csv` | 10,997 CNBC headlines, one row each: `article_id, title, published_at_wib, effective_trade_date, matched_categories, original_url, previous_jisdor, jisdor, change_idr, return_pct, alignment_reason` |
| `data/processed/cnbc_jisdor_daily.csv` | 1,202 JISDOR trading days (2021-09-01 → 2026-09-01): `jisdor, return_pct`, `news_count`, six per-category counts |
| `config/geopolitical_topics.yaml` | keyword taxonomy for the six categories (`armed_conflict, sanctions, trade_conflict, energy_geopolitics, political_instability, monetary_geoeconomic`) |
| Alignment rule | news published before the 15:00 WIB cutoff on a trading day → that day; otherwise next JISDOR trading day (`alignment_reason`: same_day_before_cutoff 4,501; after_cutoff 4,608; weekend 905; non_jisdor_day 983) |

Categories are **retrieval labels** (keyword matches), not validated relevance. Multi-label.

## 2. What Task 2 implemented

* **Target** (`src/modeling/dataset.py::build_price_features`): `y_t = 1 if return_pct_{t+1} > 0 else 0`.
  **Zero-return policy:** ties (`next_return_pct == 0`) are labelled **0** (strict `>`). Counts of such days:
  train 7, validation 2, test 4. Task 3 reuses this function unchanged, so the policy is preserved.
* **Rows:** 1,202 − 20 warm-up − 1 no-target day = 1,181 modelling days.
* **Split** (chronological 70/15/15 with 1-day purge at each boundary; purged dates 2025-02-25 and 2025-11-25).
  I verified the committed `data/splits/*.csv` against `split_summary.json`:

  | Split | Rows | Dates | share y=1 |
  |---|---:|---|---:|
  | Train | 825 | 2021-09-29 → 2025-02-24 | 0.5576 |
  | Validation | 176 | 2025-02-26 → 2025-11-24 | 0.5170 |
  | Test | 178 | 2025-11-26 → 2026-08-31 | 0.5787 |

  This matches the numbers in the Task 3 brief exactly.
* **Features** (`src/features/*`, `src/modeling/dataset.py`):
  * Price (13): lagged returns 0–4, momentum 5/20, volatility 20, MA-distance 20, day-of-week dummies.
  * Counts (7): `log1p` of total + six category counts.
  * Loughran–McDonald tone (16): overall neg/pos/unc/net + per-category net & neg (negation window 3).
  * TF-IDF → daily mean → TruncatedSVD (k ∈ {10,20,50}); vocabulary/IDF/SVD fitted on **training-window headlines only**
    (train for tuning, train+val for the final refit). CNBC boilerplate prefixes are stripped.
* **Models** (`src/modeling/train.py`): `Pipeline(StandardScaler → LogisticRegression)`. Grid: C ∈ {0.01,0.1,1,10} ×
  penalty {l1,l2} × class_weight {None,balanced}; selection by validation (accuracy, then macro-F1);
  refit on train+val; one test prediction. Variants B0 (majority), B1 (persistence), B2 (price), M1 (+counts),
  M2 (+LM), M3 (+TF-IDF/SVD), M4 (all).
* **Evaluation** (`src/modeling/evaluate.py`): accuracy, macro-F1, balanced accuracy, MCC, confusion matrix,
  McNemar (statsmodels), binomial test vs. majority, moving-block bootstrap CI (block 5), walk-forward check.
* **Pipeline entry:** `python -m src.pipeline.run_task2` (config `config/task2.yaml`), with leakage checks.

## 3. Task 2 performance (from `reports/task2_results.json`)

| Model | Test accuracy | Test macro-F1 | MCC |
|---|--:|--:|--:|
| B0 majority | 0.5787 | 0.3665 | 0.000 |
| B1 persistence | 0.5449 | 0.5325 | 0.065 |
| **B2 price only** | **0.5449** | **0.4698** | −0.005 |
| M1 | 0.5112 | 0.4997 | −0.001 |
| M2 | 0.4719 | 0.4713 | −0.043 |
| M3 | 0.5225 | 0.4760 | −0.027 |
| **M4 all NLP** | **0.5000** | **0.4882** | −0.024 |

McNemar M4 vs B2: p = 0.358. Verdict recorded by Task 2: *no evidence of added value*. These match the figures quoted
in the Task 3 brief (B2 0.545/0.470, M4 0.500/0.488). Best configs: B2 C=1 l1; M4 C=0.1 l2, svd_k=20.

**Limitations (Task 2's own, plus mine):** headlines only (13.8 words on average); LM dictionary built for 10-K text;
US-centric outlet; 56 features vs 825 training days; test CIs ≈ ±7 pp; categories are keyword labels; **the 178-day test
period has already been inspected in Task 2**, so Task 3 cannot call it unseen (see §7 below). No Task 2 unit tests
exist on the branch (tests there cover Task 1 only).

## 4. Reusable source

| Need | Reuse | Note |
|---|---|---|
| Modelling table + target + split | `src.modeling.dataset.build_modeling_table`, `price_feature_columns` | uses paths relative to the Task 2 root |
| Task 2 feature sets | `src.modeling.train.model_feature_columns`, `attach_tfidf_svd` | gives B (M4) incl. per-window TF-IDF/SVD |
| Reproduction of Task 2 | `src.modeling.train.refit_and_predict_test` | used for the reproduction check |
| Headline text / dates | `data/interim/features/cnbc_headline_features.csv` (`normalized_title`, `effective_trade_date`) | prefix-stripped titles |
| Reference predictions | `data/processed/task2_test_predictions.csv` | for Task 2 reference rows |

Name clash: Task 2 and the Task 3 staging folder both use a top-level package called `src`. `src/ablation.py`
therefore imports Task 2 modules through a small isolated loader (swaps `sys.modules['src']` temporarily).
When Task 3 modules are integrated into the repo this loader disappears.

## 5. Missing / blocked items

| Item | Status |
|---|---|
| Task 2 files in the **local** checkout | Missing (branch not checked out). Read from GitHub snapshot instead. |
| `config/task2.yaml` | Present on `javier-headline-modelling`; absent locally. Not reconstructed. |
| `reports/task2_*`, splits, `nlp_daily_features.csv` | Present on that branch; verified. |
| `torch`, `transformers` | Not installed globally → installed into `task3_review/.venv` only. |
| FinBERT weights (`ProsusAI/finbert`) | Not shipped; downloaded to the Hugging Face cache on first run (outside the repo). |
| Task 2 `requirements.txt` | Lacks torch/transformers → listed in `requirements_task3.txt` only. |

## 6. What Task 3 adds and why

Task 2's text features were (a) deterministic keyword counts, (b) a dictionary tone score built for 10-Ks, and
(c) linear TF-IDF/SVD. None captures word *context*. Task 3 adds two representations, no more:

1. **LDA (6 topics)** — an interpretable, non-contextual bag-of-words topic mixture that can reveal themes the six
   keyword categories do not capture.
2. **FinBERT (frozen) → daily mean → PCA(16)** — a contextual, finance-domain representation.

Both are fused early with the price features and fed to the same regularised logistic regression, so that any
difference is attributable to the text representation rather than model complexity.

## 7. Caveats carried into every Task 3 result

* Test-period reuse: Task 2 already looked at the test period. Task 3 scores there are not genuinely unseen for the
  research programme; any improvement is exposed to repeated-test adaptation. Hyper-parameters are fixed on validation only,
  and no feature choice (topic count, PCA dimension, window) is tuned to the test result.
* With 178 test days a one-day difference moves accuracy by 0.56 pp; ±7 pp CIs overlap for all models.
