# task3_review/ — Task 3 staging folder (for review before Git integration)

Nothing in the main repository was modified. This folder holds everything needed for Task 3: code, tests, notebook, results and report draft. **No git commit, branch or push has been made.**

## 1. What this folder contains

```text
task3_review/
├── README.md                     ← you are here
├── 00_project_audit.md           ← what Task 1/2 produced, what is missing, reproduction check
├── 01_methodology.md             ← exact methods, settings, leakage controls
├── 02_experiment_summary.md      ← all executed results in tables + status of every item
├── requirements_task3.txt        ← extra dependencies (torch, transformers, …)
├── config/
│   ├── task2_recovered_from_git.yaml   ← Task 2's config, restored verbatim from git history
│   └── lda_topic_names.json            ← post-hoc human names for the 6 LDA topics
├── src/                          ← Task 3 modules (import Task 2's src/ where possible)
│   ├── lda_topics.py             ← CountVectorizer + LDA, top words, representative headlines
│   ├── finbert_embeddings.py     ← frozen FinBERT, masked mean pooling, cache
│   ├── daily_aggregation.py      ← headline → trading day, no-news handling, PCA, trailing window
│   ├── early_fusion.py           ← builds [financial, text] features + logistic-regression pipeline
│   ├── ablation.py               ← MAIN SCRIPT: runs A/B/C1/C2/C3 end to end
│   └── evaluation.py             ← metrics, McNemar, paired CIs, all figures
├── tests/                        ← 23 tests (split integrity, leakage, shapes, smoke tests)
├── notebook/task3_experiments.ipynb   ← explanatory notebook (executed, with outputs)
├── data/splits/                  ← byte-identical copies of Task 2's train/validation/test CSVs
├── outputs/
│   ├── metrics/                  ← ablation_matrix.csv, task3_results.json, predictions, tuning log, …
│   ├── figures/                  ← 6 PNG figures
│   └── examples/                 ← error-analysis cases
├── reports/
│   ├── task3_report_draft.md     ← 5-page report draft
│   ├── architecture.svg / .mmd   ← architecture diagram (SVG for the PDF, Mermaid source)
├── cache/                        ← FinBERT embeddings (32 MB, git-ignored, regenerable)
└── .venv/                        ← local Python environment (git-ignored)
```

## 2. How Task 3 extends Task 2

Task 2 predicted whether USD/IDR (JISDOR) goes **up tomorrow** using price history plus simple text features: keyword counts, a sentiment dictionary and TF-IDF. Task 3 keeps *everything* the same (target, dates, split, classifier, tuning grid) and swaps only the **text representation** for two more advanced ones. Any change in accuracy can therefore be attributed to the text features.

## 3. Why LDA and FinBERT?

- **LDA (topic model)** discovers groups of words that tend to appear together ("topics") and gives each headline a mix of topics. It is *interpretable*: you can read each topic's words. It is *non-contextual*: word order is ignored.
- **FinBERT** is a BERT language model pretrained on financial text. It reads the whole headline in context and outputs a 768-number vector. We use it **frozen**, as a feature extractor, with no training.

Together they cover the "interpretable vs contextual" comparison the assignment asks for.

## 4. How the multimodal fusion works (early fusion)

1. Each headline becomes either 6 topic probabilities (LDA) or a 768-d vector (FinBERT).
2. All headlines assigned to the same trading day (Task 1's `effective_trade_date`) are **averaged**.
3. The FinBERT daily vector is compressed to 16 numbers with PCA.
4. These text numbers are **concatenated** with Task 2's 13 price features.
5. One logistic regression (with standardization) predicts P(up tomorrow).

See `reports/architecture.svg`.

## 5. Install

From the **repository root**, with Python 3.9 or newer:

```bash
python3 -m venv task3_review/.venv            # or: uv venv task3_review/.venv
task3_review/.venv/bin/pip install -r task3_review/requirements_task3.txt
```

The first run downloads `ProsusAI/finbert` (~440 MB) into the standard Hugging Face cache (`~/.cache/huggingface`), *not* into this folder. No GPU is needed.

## 6. Run the experiment

```bash
# from the repository root
task3_review/.venv/bin/python -m task3_review.src.ablation            # CPU, ~1 min (+~70 s for the first FinBERT encoding)
task3_review/.venv/bin/python -m task3_review.src.ablation --device auto   # use CUDA / Apple MPS if available
task3_review/.venv/bin/python -m pytest task3_review/tests -q          # 23 tests
```

The script prints the ablation matrix and writes everything to `task3_review/outputs/`. The run is deterministic (seed 42); two consecutive runs produced identical predictions.

## 7. Open the notebook

```bash
task3_review/.venv/bin/python -m ipykernel install --prefix task3_review/.venv --name task3-venv   # once
task3_review/.venv/bin/jupyter notebook task3_review/notebook/task3_experiments.ipynb
```

In VS Code, open the file and choose the interpreter `task3_review/.venv/bin/python`. The notebook is already executed, so you can simply read it. Its 14 sections follow the report. It imports the `src/` modules and reads the recorded outputs, so the heavy work is not repeated.

## 8. How to read the ablation matrix

`outputs/metrics/ablation_matrix.csv`, also summarized in `02_experiment_summary.md`:

| Column | Meaning |
|---|---|
| `accuracy` | share of the 178 test days where the predicted direction was right (primary metric) |
| `acc_ci_low/high` | 95 % block-bootstrap interval; wide intervals = uncertain |
| `macro_f1`, `balanced_accuracy` | metrics that do not reward always guessing "up" (57.9 % of test days were up) |
| `mcc` | correlation between predictions and truth; 0 = no skill |
| `TN FP FN TP` | confusion matrix |

Compare each C row against A (price only) and B (Task 2's NLP model). Then check the **paired tests** in `task3_results.json → comparisons`. A difference only counts as evidence if the CI excludes 0 and McNemar p < 0.05. **Here, none does.**

## 9. Temporary vs. keep

| Temporary / local only (do not commit) | Why |
|---|---|
| `.venv/` | local environment |
| `cache/` | regenerable FinBERT embeddings (32 MB) |
| `data/splits/` | copies of files already in the repo |
| `__pycache__/` | Python cache |

A `.gitignore` covering `.venv/`, `cache/` and `__pycache__/` is included.

## 10. Recommended files to integrate into GitHub later

| Staging file | Suggested destination |
|---|---|
| `src/lda_topics.py`, `src/finbert_embeddings.py`, `src/daily_aggregation.py` | `src/features/` |
| `src/early_fusion.py`, `src/evaluation.py` | `src/modeling/` (as `fusion.py`, `evaluate_task3.py`) |
| `src/ablation.py` | `src/pipeline/run_task3.py` (change relative imports and paths) |
| `config/task2_recovered_from_git.yaml` | restore as `config/task2.yaml`; needed by every Task 2 entry point |
| `tests/*.py` | `tests/` |
| `notebook/task3_experiments.ipynb` | `notebook/` |
| `outputs/metrics/*`, `outputs/figures/*` | `reports/task3_*` and `reports/figures/` |
| `reports/task3_report_draft.md`, `architecture.svg` | `reports/` / `docs/` |
| `requirements_task3.txt` | merge `torch`, `transformers` into `requirements.txt` |

---

## Status: what is done, what was run, what is pending

**Completed implementation**
- All six `src/` modules, the 23 tests, the notebook, the report draft and the architecture diagram.

**Executed and validated results** (2026-11-16, Apple M4 CPU, Python 3.9.6, torch 2.8.0, transformers 4.49.0, scikit-learn 1.6.1)
- Task 2 B2/M4 reproduced exactly as variants A/B.
- Full ablation A/B/C1/C2/C3, paired tests, topic/embedding/coefficient/error analyses.
- 13 leakage checks pass; 23/23 tests pass; the notebook executes with 0 errors; the rerun is bit-identical.
- **Result:** no statistically significant improvement. C2 (FinBERT) scored 0.573 vs A's 0.545 accuracy; p = 0.50, and the CI includes 0.

**Planned / not done**
- Walk-forward evaluation of the C variants (Task 2 did this only for B2/M4).
- Final PDF export of the report (draft only, for team review).
- Fixing the main repo's missing `config/`, `docs/task2_plan.md` and LM dictionary. These are reported in `00_project_audit.md` §6 and were not changed.
