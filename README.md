# Can Geopolitical News Predict USD/IDR?

**NLP research project · Team Kopi MVR · September 2021–September 2026 Data**

A reproducible study of whether global geopolitical headlines improve next-trading-day USD/IDR direction forecasts beyond recent exchange-rate history. We compare conventional NLP, topic modeling and financial transformer embeddings using a shared chronological evaluation protocol.

**Finding:** FinBERT improved test accuracy from 54.5% to 57.3%, but the difference was statistically inconclusive (McNemar p = 0.499, Holm-adjusted p = 1.00). The majority-class baseline achieved 57.9% accuracy. The evidence does not support the proposed predictive advantage under this experimental design.

![Early fusion architecture](task4/fig/architecture.png)

## Project workflow

| Task | Method | Explore |
|---|---|---|
| 1 · Data pipeline | CNBC archive collection, geopolitical filtering, JISDOR timestamp alignment | [Pipeline](src/pipeline/run_task1.py) · [Collection report](data/processed/cnbc_full_collection_report.json) |
| 2 · Baselines | Price features, keyword counts, financial sentiment, TF-IDF + SVD, logistic regression | [Notebook](notebook/task2_eda_and_experiments.ipynb) · [Results](reports/task2_results.md) |
| 3 · Multimodal NLP | LDA topics, frozen FinBERT embeddings, PCA and early fusion | [Notebook](task3_review/notebook/task3_experiments.ipynb) · [Results](task3_review/outputs/metrics/task3_results.json) · [Guide](task3_review/README.md) |
| 4 · Final evaluation | Paired significance tests, correlation screen, error analysis and recommendations | [Final analysis](task4/README.md) · [Outputs](task4/) |

## Dataset and evaluation

- CNBC historical archive, Bank Indonesia JISDOR exchange rates and the [Loughran–McDonald financial sentiment dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/).
- 124,479 sitemap records, 120,034 unique URLs, 10,997 aligned geopolitical headlines and 1,202 JISDOR observations.
- Six keyword retrieval categories: armed conflict, sanctions, trade conflict, energy geopolitics, political instability and monetary/geoeconomic events.
- Publication times are converted to Asia/Jakarta. Headlines at or after 15:00 WIB or on non-trading days are assigned to the next JISDOR day. The cutoff is a configurable research assumption.
- Binary target: whether the next trading day's return is positive (USD strengthens against IDR).
- Chronological splits: 825 training, 176 validation and 178 test days, with one day purged at each boundary. Learned text representations, scalers and models are fit within the appropriate training window.

## Results

All models below use the same 178 held-out trading days. Task 3 compares LDA and FinBERT against identical price-only and basic-NLP logistic regression baselines.

| Model | Accuracy | Macro-F1 | MCC |
|---|---:|---:|---:|
| Majority (always up) | 0.579 | 0.367 | 0.000 |
| Persistence | 0.545 | 0.533 | 0.065 |
| A · Price only | 0.545 | 0.470 | -0.005 |
| B · Price + counts, LM tone, TF-IDF/SVD | 0.500 | 0.488 | -0.024 |
| C1 · Price + LDA | 0.522 | 0.493 | -0.007 |
| C2 · Price + FinBERT | 0.573 | 0.518 | 0.077 |
| C3 · Price + LDA + FinBERT | 0.545 | 0.484 | 0.008 |

![Test accuracy and macro-F1 for all models](task4/fig/ablation.png)

FinBERT provided the strongest news-based result, with a +2.8 percentage-point accuracy difference versus price-only (paired 95% CI: −2.8 to +9.0 points). No news model met the predefined significance and performance criteria. A 48-month walk-forward evaluation also favored the price-only model over basic NLP (55.8% vs 53.4% mean monthly accuracy).

The error analysis revealed poor performance on large market moves and weak news-feature correlations. Limitations include limited test sample size, changing headline topics, headline-only inputs, and limited Indonesia-specific coverage. Future work could study volatility prediction, local sources, macroeconomic controls and a fresh test period.

## Repository layout

```text
config/           Experiment and data collection settings
data/             Raw inputs, dictionary, processed features and splits
src/              Task 1 and 2 pipelines, preprocessing, features and modeling
notebook/         Task 2 exploration and experiments
reports/          Task 2 detailed results and plots
task3_review/      Task 3 code, notebook, tests and outputs
task4/            Task 4 analysis, figures and results
tests/            Task 1 pipeline tests
docs/             Methodology and review protocol
```

## Reproduce the experiments

From the repository root, create a virtual environment (Python 3.9 was used in the original experiments) and install dependencies:

```bash
python -m venv .venv
# Activate: source .venv/bin/activate (macOS/Linux)
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r task3_review/requirements_task3.txt
```

The committed Task 1 outputs allow Tasks 2–4 to run without re-collecting CNBC news. Task 3 downloads pretrained FinBERT weights on the first run.

```bash
# Task 1: optional network collection pilot
python -m src.pipeline.run_task1 --pilot

# Task 2: feature extraction, model tuning and evaluation
python -m src.pipeline.run_task2
python -m src.modeling.export_splits

# Task 3: topic modeling, embeddings, fusion and ablation
python -m task3_review.src.ablation

# Task 4: final error analysis and figures
python task4/src/error_analysis.py
python task4/src/make_figs.py

# Task 3 tests
python -m pytest task3_review/tests -q
```

For a full Task 1 collection, run `python -m src.pipeline.run_task1 --full-range --start-date 2021-09-01 --end-date 2026-09-01 --enrichment-workers 4`. The historical archive cache is generated locally. See [Task 2 methodology](docs/task2_plan.md) for training details. The original full test suite includes legacy GDELT cleaner tests with eight reported failures; the submitted CNBC pipeline uses a separate cleaner.

## Contributors

- Farhan Adiwidya Pradana
- Adam Rizky
- Muhammad Javier

Academic NLP project, Team Kopi MVR. Market and news data are attributed to their original providers. The financial dictionary is provided for academic use; see its source for terms.

