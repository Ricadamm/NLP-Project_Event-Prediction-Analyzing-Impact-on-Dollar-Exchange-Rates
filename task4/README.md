# Task 4: Hypothesis Testing and Error Analysis

This folder has the analysis code, outputs and figures for Task 4. The Task 3 numbers we use come from the submitted Task 3 report, which matches branch `Task#3-Javi`.

## Context from the previous tasks

Project: predict whether the Bank Indonesia JISDOR USD/IDR rate goes up on the next trading day, using global geopolitical news. Team Kopi MVR.

- Task 1 (data): we scraped the CNBC historical sitemap archive (1,827 days, 124,479 records) and filtered it with a title/URL prefilter (14,763 left) and a keyword filter with six geopolitical categories (11,003 left). JISDOR has 1,202 trading days from 1 Sep 2021 to 1 Sep 2026. All times are converted to WIB. A headline before 15:00 on a trading day counts for that day, and a headline after 15:00 or on a weekend or holiday goes to the next trading day. In the end 10,997 headlines were aligned. Code is on branch `task1-cnbc-pipeline`.
- Task 2 (baseline): the target is next-day direction (1 if the dollar strengthens). We split by time (825 train / 176 validation / 178 test days, with a one-day gap at each boundary). Baselines are majority class, persistence, and a logistic regression on 13 price features (B2). Adding keyword counts, Loughran-McDonald tone and TF-IDF/SVD (M4) did not help (0.500 vs 0.545 accuracy, McNemar p = 0.358). Code is on branch `javier-headline-modelling`.
- Task 3 (refinement): we tried LDA topics (static) and frozen FinBERT embeddings (contextual) fused early with the price features in the same logistic regression, with an ablation of A, B, C1, C2 and C3. FinBERT (C2) was best (0.573 accuracy, 0.518 macro-F1) but not significantly better than the baseline. Code is on branch `Task#3-Javi`.

## Hypothesis testing

Hypothesis: geopolitical news (CNBC headlines) helps predict the next-day direction of USD/IDR (JISDOR) beyond what past prices already tell us.

Verdict: the hypothesis was not supported under the tested experimental design.

| Model | Test acc | Macro-F1 | MCC |
|---|---|---|---|
| Majority (always up) | 0.579 | 0.367 | 0.000 |
| A: time-series baseline | 0.545 | 0.470 | -0.005 |
| B: + basic NLP (counts, LM, TF-IDF) | 0.500 | 0.488 | -0.024 |
| C1: + LDA topics (static) | 0.522 | 0.493 | -0.007 |
| C2: + FinBERT (contextual) | 0.573 | 0.518 | 0.077 |
| C3: + LDA + FinBERT | 0.545 | 0.484 | 0.008 |

- The best model (C2) is +2.8 pp over the baseline, but the paired 95% CI is [-2.8, +9.0] pp and McNemar p = 0.50. The smallest p-value of all comparisons is 0.14, and Holm-adjusted p is 0.86 or higher.
- No model beats "always up" on accuracy.
- With 178 test days, accuracy has about +/-7 pp of noise, so small real effects can't be seen.
- Our correlation screen (`corr.csv`) agrees: no news feature is significant against next-day direction or move size, but 20-day volatility is (rho = 0.19 with the size of the next move).

## Error analysis

- Large moves are the weak spot: on the 37 large-move days the baseline is right 32% of the time and the basic NLP model 43%.
- Accuracy drops in the most volatile month (June 2026): 30% and 40%.
- Biggest misses (see `analysis.json`): 2026-06-12 (-1.13%), 2026-05-13, 2026-04-22, 2026-06-05, 2026-08-07. Most of them have war or energy headlines, and the models read them as dollar-bullish while the rupiah did the opposite.
- Reasons: same headline theme gives different outcomes, daily labels are too rough, topics drift over time, CNBC has little Indonesia coverage, and there is little data.

## Recommendations

1. Predict volatility or large-move days instead of direction.
2. Use Indonesian and emerging-market sources and full article text.
3. Add yields, DXY, oil and BI rate as controls.
4. Use intraday or event-study timing and longer horizons.
5. Fine-tune or improve the text model only with more data.
6. Evaluate with walk-forward on many months and a fresh test period.

## Files

- `src/error_analysis.py` makes the correlation screen and the misprediction analysis (reads `data/splits/` and `data/processed/`).
- `src/make_figs.py` makes the figures in `fig/`.
- `analysis.json`, `corr.csv`, `monthly.csv`, `newsq.csv` are the outputs of the analysis script.

Run from the repository root with the dependencies installed:

```bash
python task4/src/error_analysis.py
python task4/src/make_figs.py
```

The two Task 3 figures in `fig/` are preserved from the submitted analysis. The corresponding experiment figures are also available in `task3_review/outputs/figures/`.

