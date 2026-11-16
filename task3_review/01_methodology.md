# 01 — Methodology (what was decided *before* looking at Task 3 results)

## Fixed from Task 2 (not changed)
* Target `y_t = 1[return_pct_{t+1} > 0]`; ties (zero next-day return) → 0. Built by Task 2's own
  `build_price_features`, reused unchanged. Next-day prediction, never same-day.
* Rows, chronological split (825 / 176 / 178), 1-day boundary purge. Verified date-by-date and target-by-target against
  the committed `data/splits/*.csv` (copied to `data/splits/`). No random split anywhere.
* News↔market association is `effective_trade_date` (15:00 WIB cutoff, Task 1).
* Classifier family: `Pipeline(imputer → StandardScaler → LogisticRegression)`.

## Variants (all on the identical 178 test days)
| ID | Features | #features |
|---|---|--:|
| A | 13 price features (= Task 2 B2 features) | 13 |
| B | Task 2 M4 features: price + counts + LM tone + TF-IDF/SVD(k=20) | 56 |
| C1 | price + `log_news_count`, `has_news` + 6 LDA daily topic means | 21 |
| C2 | price + `log_news_count`, `has_news` + 16 FinBERT-PCA | 31 |
| C3 | price + `log_news_count`, `has_news` + 6 LDA + first 8 FinBERT-PCA | 29 |

A and B are **re-fitted under the Task 3 protocol** (same C grid, L2, no class weighting), so A/B/C are a controlled
comparison. Task 2's own scores (different, wider grid incl. L1/class weights) are shown separately as *reference
results*, and a reproduction check confirms the Task 2 pipeline reproduces its committed predictions.
Volume features (`log_news_count`, `has_news`) are in every C variant so text *content* is compared on equal volume footing.
C3 uses 8 PCA components (pre-specified "compact" choice, not tuned).

## Text representations
* **LDA** — `CountVectorizer` (English stop-words, alphabetic tokens ≥2 letters, min_df 5, max_df 0.5, ≤3000 terms) +
  `LatentDirichletAllocation(n_components=6, batch, 30 iter, seed 42)`, fitted on in-window headlines only.
  Headline → topic probabilities; day → arithmetic mean (sums to 1). Dominant topic = argmax; entropy computable via
  `lda_topics.topic_entropy`. Topic names are **post-hoc**; topics are not forced onto the six keyword categories.
* **FinBERT** — `ProsusAI/finbert`, frozen (eval, `torch.no_grad`, no fine-tuning), `AutoTokenizer`/`AutoModel`,
  max length 64 tokens, attention-mask-aware mean pooling of last hidden state → 768-d per headline;
  day → mean; PCA(16) fitted on in-window daily embeddings (days with news) only.
  Metadata (revision, truncation, device, batch size) in `outputs/metrics/finbert_meta.json`.
* **No-news days** are kept: LDA mean = uniform `1/K`, PCA = 0 (the training-mean embedding), `log_news_count = 0`, `has_news = 0`.

## Fit windows (leakage control)
Two fits, exactly as Task 2: (1) **tuning fit** = headlines with `effective_trade_date ≤ last train date` → choose `C` on
validation; (2) **final fit** = headlines ≤ last validation date → refit on train+validation → predict test once.
Vectorizer, LDA, PCA, imputer and scaler are refit inside each window; validation/test rows are only transformed.
FinBERT itself is a fixed pretrained model: its weights carry knowledge from outside this dataset, but nothing is fitted to it.

## Hyper-parameter selection
Only `C ∈ {0.01, 0.1, 1, 10}` (L2), selected on validation by (accuracy, macro-F1), ties → stronger regularisation.
Not tuned: topic count (fixed at 6), PCA dimension (16 / 8), window (same-day). Nothing is selected using test results.

## Sensitivities (reported, **not** used for selection)
* Trailing 3-trading-day mean of the LDA/PCA daily features (`*_w3`), using day t and the two prior trading days only.
* LDA topic count 4/6/8 — **validation only**.

## Evaluation
Accuracy (primary), macro-F1, precision/recall (up-class and macro), balanced accuracy, MCC, confusion matrix.
Paired comparisons of every C variant against A and B on the same days: McNemar (exact when <25 discordant pairs,
continuity-corrected otherwise) and a moving-block bootstrap (block 5, 2,000 resamples, seed 42) 95% CI for the accuracy difference.
No multiple-comparison correction is applied (6 comparisons per reference); p-values are descriptive.

## Leakage checklist → where enforced
| Requirement | Enforcement |
|---|---|
| no random split / no duplicate dates / purge preserved | `ablation.verify_splits` asserts; `tests/test_temporal_integrity.py` |
| target not same-day | assertion `y == (next_return_pct > 0)` in `ablation.run` |
| vectorizer/LDA/PCA fit only on fit window | asserts in `early_fusion.build_text_block`; tests corrupt future data and check fit-window rows unchanged |
| scaler/imputer never see test | they sit inside the `Pipeline` fitted on `fit_idx` only |
| trailing window sees no future | `daily_aggregation.trailing_mean` + unit test |
| same observations in all variants | all variants indexed by the same `te` indices |
| topic interpretation uses no labels | LDA fitting is unsupervised; `y` never enters text fitting |

## Not done / out of scope
Zero-return target sensitivity (dropping ties) — not run. BERTopic/NMF/t-SNE/UMAP/fine-tuning — deliberately excluded.
