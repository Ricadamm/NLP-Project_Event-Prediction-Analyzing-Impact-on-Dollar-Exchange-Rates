# 02 — Experiment Summary (executed results)

All numbers come from `outputs/metrics/task3_results.json` and `outputs/metrics/ablation_matrix.csv`, produced by `python -m task3_review.src.ablation` on 2026-11-16. The run was executed twice and was bit-for-bit identical both times.

## Status

| Item | Status |
|---|---|
| Audit, recovery of the Task 2 config from git | ✅ done |
| A and B re-run with Task 2 code | ✅ **identical** to Task 2's B2/M4 test predictions (max probability difference 6e-17) |
| LDA (K = 6), FinBERT extraction (10,997 × 768, CPU, 68 s), daily aggregation, PCA(16) | ✅ done |
| Validation tuning, train+val refit, single test prediction for A/B/C1/C2/C3 | ✅ done |
| Paired McNemar + accuracy-difference CIs, Holm adjustment | ✅ done |
| Topic interpretation, embedding PCA plot, coefficients, error analysis | ✅ done |
| 3-day trailing window vs same-day (validation) | ✅ done |
| LDA K ∈ {4, 6, 8} sensitivity (validation only) | ✅ done |
| Leakage checklist (13 items) | ✅ all assertions pass |
| Tests (`task3_review/tests`) | ✅ 23 passed |
| Walk-forward re-evaluation of C variants | ⏸ NOT RUN (not required; Task 2's walk-forward for B2/M4 still stands) |
| Zero-return target sensitivity | ⏸ NOT RUN (primary policy kept; no alternative proposed) |

## Ablation matrix — test period (178 trading days, 2025-11-26 → 2026-08-31)

| ID | Features | # feat | Val acc | **Test acc** [95 % block-bootstrap CI] | Macro-F1 | Prec (up) | Recall (up) | Bal. acc | MCC | TN / FP / FN / TP |
|---|---|--:|--:|---|--:|--:|--:|--:|--:|---|
| A | Financial only | 13 | 0.574 | **0.545** [0.472, 0.624] | 0.470 | 0.577 | 0.796 | 0.498 | −0.005 | 15 / 60 / 21 / 82 |
| B | + counts, LM, TF-IDF/SVD | 56 | 0.557 | **0.500** [0.433, 0.568] | 0.488 | 0.569 | 0.563 | 0.488 | −0.024 | 31 / 44 / 45 / 58 |
| C1 | + LDA topics | 21 | **0.580** | **0.522** [0.466, 0.584] | 0.493 | 0.576 | 0.660 | 0.497 | −0.007 | 25 / 50 / 35 / 68 |
| C2 | + FinBERT PCA | 31 | 0.574 | **0.573** [0.511, 0.640] | **0.518** | 0.600 | 0.786 | **0.533** | **0.077** | 21 / 54 / 22 / 81 |
| C3 | + LDA + FinBERT | 37 | 0.551 | **0.545** [0.478, 0.624] | 0.484 | 0.581 | 0.767 | 0.503 | 0.008 | 18 / 57 / 24 / 79 |

Reference: majority class (always "up") reaches 0.579 accuracy on test but 0.367 macro-F1; the test period is 57.9 % up-days.

Selected configs. A: C = 1, L1. B: C = 0.1, L2, svd_k = 20. C1, C2, C3: C = 0.01, L2, no class weight, **3-day trailing window**.

## Paired comparisons (same 178 days)

| Comparison | Δ accuracy | Normal 95 % CI | Block-bootstrap 95 % CI | Discordant (ref-only / new-only correct) | McNemar p | Holm p (6 tests) |
|---|--:|---|---|---|--:|--:|
| C1 vs A | −0.022 | [−0.099, +0.054] | [−0.096, +0.056] | 26 / 22 | 0.665 | 1.000 |
| C2 vs A | +0.028 | [−0.037, +0.093] | [−0.028, +0.090] | 15 / 20 | 0.499 | 1.000 |
| C3 vs A | 0.000 | [−0.068, +0.068] | [−0.062, +0.067] | 19 / 19 | 0.871 | 1.000 |
| C1 vs B | +0.022 | [−0.057, +0.102] | [−0.051, +0.090] | 24 / 28 | 0.677 | 1.000 |
| C2 vs B | +0.073 | [−0.017, +0.163] | [−0.017, +0.169] | 27 / 40 | 0.143 | 0.856 |
| C3 vs B | +0.045 | [−0.040, +0.130] | [−0.045, +0.135] | 26 / 34 | 0.366 | 1.000 |
| B vs A (Task 2 check) | −0.045 | [−0.129, +0.039] | [−0.140, +0.039] | 33 / 25 | 0.358 | — |

## Validation-only diagnostics

| Variant | Same-day best val acc | 3-day trailing best val acc |
|---|--:|--:|
| C1 | 0.568 | 0.580 |
| C2 | 0.511 | 0.574 |
| C3 | 0.540 | 0.551 |

| LDA K | Held-out val perplexity | C1 best val acc |
|--:|--:|--:|
| 4 | 1,086 | 0.585 |
| **6 (primary)** | 1,304 | 0.580 |
| 8 | 1,497 | 0.568 |

K = 4 is marginally better on validation (+0.006 accuracy, i.e. one day out of 176). The pre-specified K = 6 was kept, because the gap is within noise and changing it after looking would add a researcher degree of freedom.

## Answer to the research question

**No.** On identical test days, neither LDA topics nor frozen FinBERT embeddings yield a statistically detectable improvement over the price-only baseline (A) or the basic-NLP baseline (B). Every paired CI includes zero, and no McNemar p is below 0.14 (none below 0.85 after Holm). FinBERT (C2) is the only variant that beats A on accuracy (+2.8 pp), macro-F1 (+0.048), balanced accuracy (+0.035) and MCC (0.077 vs −0.005). Its up-day recall is marginally lower (0.786 vs 0.796). This is the most promising direction, but the evidence is **inconclusive**. In addition, the validation winner (C1) is not the test winner (C2).
