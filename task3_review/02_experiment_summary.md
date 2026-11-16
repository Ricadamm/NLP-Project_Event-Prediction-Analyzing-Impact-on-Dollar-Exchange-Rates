# 02 — Experiment summary (all numbers computed by `python -m src.ablation`; source: `outputs/metrics/`)

Run: Python 3.10, CPU, torch 2.14.1, transformers 5.20.2, seed 42. FinBERT embedded 10,997 headlines
(768-d, max 64 tokens, **0 truncated**, mean 19.7 / max 39 tokens). PCA used 16 components.

## Integrity checks that passed
* Split files = Task 2 split, row-by-row (dates, target); no date in two splits; purge dates absent.
* Target = `1[next_return > 0]`; ties labelled 0 (train 7, validation 2, test 4).
* **Task 2 reproduction:** re-running Task 2's own B2 and M4 code with its recorded configs gave predictions
  **identical** to the committed `task2_test_predictions.csv` (0 disagreements). Task 2 numbers are therefore reproducible.
* 10 unit tests pass (`tests/`): fit-window leakage, trailing window, effective-date aggregation, shapes, neutral fill.

## Test-period ablation (n = 178 identical days; majority-class accuracy = 0.579)
| Model | #feat | C (val-selected) | Val acc | **Test acc** | Test macro-F1 | Prec(up) | Rec(up) | Bal. acc | MCC | Confusion [[TN,FP],[FN,TP]] |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| A  price only | 13 | 1 | 0.557 | **0.556** | 0.483 | 0.585 | 0.806 | 0.510 | +0.024 | [[16, 59], [20, 83]] |
| B  Task 2 M4 features | 56 | 0.1 | 0.557 | **0.500** | 0.488 | 0.569 | 0.563 | 0.488 | −0.024 | [[31, 44], [45, 58]] |
| C1 + LDA | 21 | 0.1 | 0.562 | **0.494** | 0.475 | 0.560 | 0.592 | 0.476 | −0.048 | [[27, 48], [42, 61]] |
| C2 + FinBERT-PCA16 | 31 | 0.1 | 0.511 | **0.517** | 0.488 | 0.573 | 0.650 | 0.492 | −0.017 | [[25, 50], [36, 67]] |
| C3 + LDA + FinBERT-PCA8 | 29 | 10 | 0.534 | **0.528** | 0.484 | 0.575 | 0.709 | 0.494 | −0.012 | [[21, 54], [30, 73]] |

Task 2 *reference* results (their own wider grid; not re-measured by Task 3): B2 0.545 / 0.470, M4 0.500 / 0.488.
A here (0.556) differs from Task 2's B2 (0.545) only because of the Task 3 protocol (L2, C-grid only, no L1/class-weights).

## Paired comparisons (same 178 days; accuracy difference = model − reference)
| Model | vs | Δ acc | 95% block-bootstrap CI | McNemar p | ref-only / model-only correct |
|---|---|--:|---|--:|---|
| B | A | −0.056 | [−0.146, +0.028] | 0.237 | 34 / 24 |
| C1 | A | −0.062 | [−0.129, +0.006] | 0.091 | 23 / 12 |
| C1 | B | −0.006 | [−0.079, +0.062] | 1.000 | 22 / 21 |
| C2 | A | −0.039 | [−0.101, +0.028] | 0.349 | 24 / 17 |
| C2 | B | +0.017 | [−0.067, +0.101] | 0.791 | 27 / 30 |
| C3 | A | −0.028 | [−0.096, +0.039] | 0.511 | 21 / 16 |
| C3 | B | +0.028 | [−0.062, +0.118] | 0.614 | 29 / 34 |

(Row B vs A means B minus A; the CSV lists both orientations.)
No difference is statistically distinguishable from zero; no multiple-comparison correction was applied.

## Sensitivities (not used for selection)
* **Trailing 3-day mean** (test acc / macro-F1 / MCC): C1_w3 0.506/0.495/−0.010; **C2_w3 0.567/0.514/+0.065**;
  C3_w3 0.522/0.498/+0.001. C2_w3 vs A: Δ +0.011, McNemar p = 0.87; vs B: Δ +0.067, p = 0.18. This is the only
  variant above A numerically; it is one of eight variants examined, was not pre-selected, and is not significant.
* **LDA topic count (validation only, C1):** K=4 0.568, K=6 0.5625, K=8 0.557 (perplexity 1087 / 1306 / 1442).
  Differences are 1–2 validation days; K stays 6 as specified.

## Discordant test days (A vs model)
C1: A right/model wrong 23, A wrong/model right 12. C2: 24 / 17. C3: 21 / 16. Full list with probabilities, dominant LDA
topic, headlines and indicators: `outputs/examples/discordant_dates.csv`.

## Interpretation
* Adding LDA topics and/or FinBERT features did **not** improve test accuracy over the price-only model; the point
  estimates for C1–C3 are below A and within ±0.03 of B. All are below the majority-class accuracy (0.579) and MCC ≈ 0.
* The ordering A > B > C is within sampling noise (CI half-width ≈ 0.07–0.09); the data cannot rank these models.
* The validation set did not favour the text models either (C2 val acc 0.511 is below the 0.517 validation majority share).
* Coefficients: text features receive non-trivial weights (e.g. `finbert_pca_16/10/06`, `lda_topic_5`), but non-zero weights in a fitted
  linear model are not evidence of predictive signal, given the test result.
* Embedding PCA plot: headlines from high- and low-|move| days overlap almost completely — no visible separation.

## Not run / limitations
* Zero-return target sensitivity: **NOT RUN**.
* One LDA seed and one train/val/test split; no repeated-seed variance estimate.
* The test period was already inspected in Task 2, so these are not unseen-data results for the programme as a whole.
* Headlines only (≈14 words); FinBERT was pretrained on financial *English text*, not Indonesian rupiah drivers; CNBC is US-centric.
