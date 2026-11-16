"""Metrics, paired significance tests and descriptive plots for the ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from statsmodels.stats.contingency_tables import mcnemar


def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision_up": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_up": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),  # [[TN,FP],[FN,TP]]
        "n": int(len(y_true)),
        "share_pred_up": float(np.mean(y_pred)),
    }


def mcnemar_paired(y_true, pred_ref, pred_new) -> dict:
    y_true, a, b = map(np.asarray, (y_true, pred_ref, pred_new))
    ca, cb = a == y_true, b == y_true
    ref_only, new_only = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    table = [[int(np.sum(ca & cb)), ref_only], [new_only, int(np.sum(~ca & ~cb))]]
    if ref_only + new_only == 0:
        p = 1.0
    else:
        p = float(mcnemar(table, exact=(ref_only + new_only) < 25, correction=True).pvalue)
    return {"ref_only_correct": ref_only, "new_only_correct": new_only, "p_value": p}


def paired_accuracy_diff_ci(y_true, pred_ref, pred_new, *, block_size=5, n_resamples=2000, seed=42, ci=0.95) -> dict:
    """Moving-block bootstrap CI of acc(new) - acc(ref) on identical days."""
    y_true, a, b = map(np.asarray, (y_true, pred_ref, pred_new))
    d = (b == y_true).astype(float) - (a == y_true).astype(float)
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block_size))
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        starts = rng.integers(0, n - block_size + 1, size=nb)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        diffs[i] = d[idx].mean()
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def compare_to_references(y_true, preds: dict, refs=("A", "B")) -> list[dict]:
    rows = []
    for name, p in preds.items():
        for r in refs:
            if name == r or r not in preds:
                continue
            m = mcnemar_paired(y_true, preds[r], p)
            ci = paired_accuracy_diff_ci(y_true, preds[r], p)
            rows.append({"model": name, "reference": r, "acc_diff": ci["diff"], "ci_low": ci["ci_low"],
                         "ci_high": ci["ci_high"], "mcnemar_p": m["p_value"],
                         "ref_only_correct": m["ref_only_correct"], "model_only_correct": m["new_only_correct"]})
    return rows


# ---------------------------------------------------------------- plots / descriptive tables
def plot_metric_bars(metrics: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(metrics)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, [metrics[n]["accuracy"] for n in names], 0.4, label="Accuracy")
    ax.bar(x + 0.2, [metrics[n]["macro_f1"] for n in names], 0.4, label="Macro-F1")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x, names, rotation=20)
    ax.set_ylim(0, 0.8)
    ax.set_title("Test-period accuracy and macro-F1 (identical 178 days)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_topic_prevalence(daily_lda: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = daily_lda.dropna().resample("QE").mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.stackplot(m.index, m.to_numpy().T, labels=[f"topic {k}" for k in range(m.shape[1])])
    ax.set_title("LDA topic prevalence over time (quarterly mean of daily topic means)")
    ax.legend(loc="upper left", ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_embedding_pca(emb2d: np.ndarray, high_vol: np.ndarray, split_label: np.ndarray, path, thr: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for ax, lab in zip(axes, ["train-period headlines", "test-period headlines"]):
        m = split_label == lab
        for flag, col, name in [(0, "#9aa5b1", "low |move|"), (1, "#c53030", "high |move|")]:
            s = m & (high_vol == flag)
            ax.scatter(emb2d[s, 0], emb2d[s, 1], s=5, alpha=0.35, c=col, label=f"{name} (n={s.sum()})")
        ax.set_title(lab)
        ax.legend(markerscale=3, fontsize=8)
    fig.suptitle(f"FinBERT headline embeddings, 2-D PCA fitted on train headlines "
                 f"(high = |JISDOR return| >= train Q3 = {thr:.3f}%). Descriptive only.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(coef_tables: dict, path, top=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(coef_tables)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        t = coef_tables[n].head(top * 2).iloc[::-1]
        ax.barh(t["feature"], t["coef"], color=np.where(t["coef"] > 0, "#2b6cb0", "#c53030"))
        ax.set_title(f"{n}: largest |standardised coef|", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
