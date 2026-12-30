# Task 3 — Multimodal NLP and model refinement

Extends the Task 2 price-only and basic NLP baselines with six LDA topics and frozen FinBERT embeddings (768 dimensions, reduced to 16 daily PCA components). Early fusion concatenates text with price features and uses the same regularized logistic regression and chronological split.

## Run from the repository root

```bash
python -m pip install -r task3_review/requirements_task3.txt
python -m task3_review.src.ablation
python -m pytest task3_review/tests -q
```

The first run downloads the pretrained FinBERT model. Local embedding caches and reconstructed split copies are ignored by Git.

- [Executed notebook](notebook/task3_experiments.ipynb)
- [Ablation matrix](outputs/metrics/ablation_matrix.csv)
- [Paired statistical comparisons](outputs/metrics/task3_results.json)
- [Figures](outputs/figures/)
- [Architecture](reports/architecture.svg)

The submitted experiment uses the implementation from `Task#3-Javi`, also carried into Task 4. FinBERT reaches 0.573 accuracy and 0.518 macro-F1; the paired improvement over the price-only baseline is inconclusive (p = 0.499).

