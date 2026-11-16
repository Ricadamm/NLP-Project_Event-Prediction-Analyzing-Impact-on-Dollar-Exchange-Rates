# task3_review/ — Task 3 staging folder (for your review; nothing here is committed)

## 1. What this folder contains
```
task3_review/
├── README.md                      ← you are here
├── 00_project_audit.md            ← what Tasks 1/2 produced, what was missing, reproduction check
├── 01_methodology.md              ← methods, settings, leakage controls
├── 02_experiment_summary.md       ← executed results in tables, limitations, NOT RUN items
├── requirements_task3.txt         ← extra dependencies (torch, transformers, ...)
├── config/
│   ├── task2_config_copy.yaml     ← verbatim copy of Task 2's config/task2.yaml (read from branch javier-headline-modelling)
│   └── lda_topic_names.json       ← post-hoc human names for the 6 LDA topics (not ground truth)
├── src/                           ← lda_topics, finbert_embeddings, daily_aggregation, early_fusion,
│                                    evaluation, ablation (MAIN: python -m src.ablation)
├── tests/                         ← 10 tests (split integrity, fit-window leakage, shapes, smoke)
├── notebook/task3_experiments.ipynb   ← executed notebook with outputs
├── data/splits/                   ← copies of Task 2's train/validation/test CSVs
├── outputs/
│   ├── metrics/                   ← ablation_matrix.csv, results.json, paired_comparisons*.csv, tuning_log.csv,
│   │                                task3_test_predictions.csv, lda_topics.json, coefficients.json, finbert_meta.json
│   ├── figures/                   ← 4 result PNGs + architecture_early_fusion.svg
│   └── examples/discordant_dates.csv  ← error-analysis cases
├── reports/                       ← task3_report_draft.md, architecture.svg, architecture.mmd
├── cache/                         ← FinBERT embeddings (git-ignored, regenerable)
└── .venv/                         ← local Python environment (git-ignored)
```
Note: `config/task2_config_copy.yaml` is a copy read from the GitHub branch, not "restored from git history"; the code reads the
config from `--task2-root`, so this copy is for reference only.

## 2. How Task 3 extends Task 2
Same target (next-day `return > 0`, ties → 0), same rows, same split and purge, same classifier family. Only the **text
representation** changes: Task 2 used keyword counts, Loughran–McDonald tone and TF-IDF/SVD; Task 3 adds LDA topics and frozen FinBERT embeddings.

## 3. Why LDA and FinBERT
LDA = interpretable, non-contextual topic mixture (can show themes the six keyword categories miss).
FinBERT = contextual, finance-domain encoder used as a fixed feature extractor (no fine-tuning). Two methods keep the comparison simple.

## 4. How the fusion works (early fusion)
Headlines → LDA topic probabilities / FinBERT embeddings → mean per `effective_trade_date` (FinBERT then PCA-16) →
concatenate with the 13 price features → imputer → scaler → L2 logistic regression (only `C` tuned, on validation).
See `outputs/figures/architecture_early_fusion.svg`.

## 5. Install
Python 3.10 with the repo's existing packages (pandas, numpy, scikit-learn, scipy, statsmodels, matplotlib, PyYAML), plus:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_task3.txt
```
(I used a venv at `task3_review/.venv`; it is git-ignored.) FinBERT weights (~440 MB) download on first run into the Hugging Face cache, not into this folder.

## 6. Run
Task 2 files are **not** on your current branch (`task1-data-pipeline`). They are on GitHub branch `javier-headline-modelling`.
If this folder sits inside the Task 2 repo (e.g. the zip of `javier-headline-modelling` with `task3_review/` added), `--task2-root` is detected automatically. Otherwise check that branch out (or copy it) somewhere, then:
```bash
cd task3_review
python -m src.ablation --task2-root /path/to/checkout-of-javier-headline-modelling
python -m pytest tests -q
```
First run embeds 10,997 headlines (a few minutes on CPU; cached in `cache/`). Add `--device cuda` for GPU. The run I did used a read-only
download of that branch kept outside your repo; results are fully reproducible (seed 42).

## 7. Read the notebook
`jupyter lab notebook/task3_experiments.ipynb` (run from `task3_review/`); outputs are already saved in it.

## 8. Interpret the ablation matrix (`outputs/metrics/ablation_matrix.csv`)
Rows: **A** price only, **B** Task 2 features, **C1** +LDA, **C2** +FinBERT, **C3** +both; `*_w3` = trailing-3-day sensitivity (not selected).
Primary metric = test accuracy; compare it with macro-F1/MCC (accuracy alone is misleading when the majority share is 0.579).
`paired_comparisons.csv` gives Δaccuracy, a bootstrap CI and McNemar p versus A and B; **if the CI contains 0 the difference is not demonstrated.**
Headline result: no text variant beats price-only on accuracy; no difference is significant. Details in `02_experiment_summary.md`.

## 9. Temporary files (do not commit)
`.venv/`, `cache/` (embeddings), `__pycache__/`, `run_log.txt`, `pip_torch.log` (already in `.gitignore`).

## 10. Suggested files to integrate later
`src/lda_topics.py`, `finbert_embeddings.py`, `daily_aggregation.py`, `early_fusion.py` → `src/features/` and `src/modeling/`;
`ablation.py` + `evaluation.py` → `src/pipeline/run_task3.py` / `src/modeling/` (drop the `load_task2` import shim — it only exists because
this folder and Task 2 both call their package `src`); `tests/`; `requirements_task3.txt` merged into `requirements.txt`;
the notebook, `reports/task3_report_draft.md`, and `outputs/metrics` + `outputs/figures`. Not needed: `data/splits/` (already in Task 2), `.venv`, `cache`.

## Status
* **Completed implementation:** all modules, driver, tests, notebook, report draft.
* **Executed and validated results:** full ablation incl. Task 2 reproduction check, sensitivities, interpretability outputs (see `02_experiment_summary.md`).
* **Planned / not done:** zero-return target sensitivity (NOT RUN); multi-seed variance; final submission PDF (draft only);
  Task 3 code is not yet integrated into the main repo and was run against a snapshot of the Task 2 branch, not your working tree.
