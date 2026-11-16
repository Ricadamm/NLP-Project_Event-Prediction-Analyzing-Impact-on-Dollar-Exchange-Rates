"""Evaluation, paired comparisons and interpretation plots for Task 3.

Metric, McNemar and block-bootstrap implementations are imported from
Task 2 (`src.modeling.evaluate`) so both tasks score models identically.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from src.modeling.evaluate import block_bootstrap_ci, classification_metrics, mcnemar_test

BOOTSTRAP = {"block_size": 5, "n_resamples": 1000, "random_state": 42}  # = Task 2 config


def full_metrics(y_true, y_pred) -> dict:
    """Task 2 metrics + precision/recall of the 'up' class (y=1) and macro averages."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    metrics = classification_metrics(y_true, y_pred)
    metrics["precision_up"] = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    metrics["recall_up"] = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    metrics["precision_macro"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["recall_macro"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["bootstrap"] = block_bootstrap_ci(y_true, y_pred, **BOOTSTRAP)
    return metrics


def paired_accuracy_difference(y_true, pred_ref, pred_new, block_size=5, n_resamples=1000, random_state=42) -> dict:
    """Accuracy(new) - accuracy(ref) on the same days, with two simple CIs.

    * normal approximation on the paired per-day differences d_i in {-1,0,1};
    * moving-block bootstrap (same blocks for both models, like Task 2).
    """
    y_true, pred_ref, pred_new = map(np.asarray, (y_true, pred_ref, pred_new))
    d = (pred_new == y_true).astype(float) - (pred_ref == y_true).astype(float)
    n = len(d)
    diff = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")

    rng = np.random.default_rng(random_state)
    n_blocks = int(np.ceil(n / block_size))
    boots = []
    for _ in range(n_resamples):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        boots.append(d[idx].mean())
    return {
        "accuracy_difference": diff,
        "normal_ci_95": [diff - 1.96 * se, diff + 1.96 * se],
        "block_bootstrap_ci_95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "n_days": int(n),
    }


def compare(y_true, pred_ref, pred_new) -> dict:
    return {"mcnemar": mcnemar_test(y_true, pred_ref, pred_new), **paired_accuracy_difference(y_true, pred_ref, pred_new)}


def holm_adjust(p_values: dict) -> dict:
    """Holm-Bonferroni adjustment for a family of p-values {name: p}."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = running
    return adjusted


def metrics_table(metrics: dict, order=("A", "B", "C1", "C2", "C3")) -> pd.DataFrame:
    rows = []
    for model_id in order:
        m = metrics[model_id]
        cm = m["confusion_matrix"]
        rows.append({
            "model": model_id,
            "accuracy": m["accuracy"],
            "acc_ci_low": m["bootstrap"]["accuracy_ci"][0],
            "acc_ci_high": m["bootstrap"]["accuracy_ci"][1],
            "macro_f1": m["macro_f1"],
            "precision_up": m["precision_up"],
            "recall_up": m["recall_up"],
            "balanced_accuracy": m["balanced_accuracy"],
            "mcc": m["mcc"],
            "TN": cm[0][0], "FP": cm[0][1], "FN": cm[1][0], "TP": cm[1][1],
            "pred_up_rate": m["positive_rate_pred"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots ---

def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ablation(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(table))
    w = 0.38
    yerr = np.vstack([table["accuracy"] - table["acc_ci_low"], table["acc_ci_high"] - table["accuracy"]])
    ax.bar(x - w / 2, table["accuracy"], w, yerr=yerr, capsize=3, label="Directional accuracy (95% block-bootstrap CI)", color="#2b6cb0")
    ax.bar(x + w / 2, table["macro_f1"], w, label="Macro-F1", color="#dd6b20")
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(table["model"])
    ax.set_ylim(0, 0.8)
    ax.set_title("Task 3 ablation — test period (178 trading days)")
    ax.legend(fontsize=8, loc="upper right")
    return _save(fig, path)


def plot_topic_words(top_words: dict, names: dict, path: Path) -> Path:
    k = len(top_words)
    cols = 3
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    for ax, (topic, words) in zip(np.ravel(axes), top_words.items()):
        labels = [w for w, _ in words][::-1]
        values = [p for _, p in words][::-1]
        ax.barh(labels, values, color="#2b6cb0")
        ax.set_title(f"Topic {topic}: {names.get(topic, '')}", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in np.ravel(axes)[k:]:
        ax.axis("off")
    fig.suptitle("LDA topics — 10 highest-probability words (fit window = train + validation)", fontsize=10)
    return _save(fig, path)


def plot_topic_prevalence(daily_topics: pd.DataFrame, topic_cols: list[str], names: dict, boundaries: list, path: Path) -> Path:
    monthly = daily_topics.loc[daily_topics["has_news"] == 1, topic_cols].resample("M").mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.stackplot(monthly.index, monthly.T.to_numpy(), labels=[f"T{i}: {names.get(i, '')}" for i in range(len(topic_cols))], alpha=0.85)
    for b in boundaries:
        ax.axvline(pd.Timestamp(b), color="black", lw=1, ls="--")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean daily topic share")
    ax.set_title("LDA topic prevalence over time (monthly mean; dashed = train|val|test boundaries)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save(fig, path)


def plot_embedding_pca(coords: np.ndarray, high_vol: np.ndarray, split: np.ndarray, threshold: float, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, name in zip(axes, ["train", "validation+test"]):
        mask = split == "train" if name == "train" else split != "train"
        lo = mask & ~high_vol
        hi = mask & high_vol
        ax.scatter(coords[lo, 0], coords[lo, 1], s=3, alpha=0.35, color="#a0aec0", label="low |return| day")
        ax.scatter(coords[hi, 0], coords[hi, 1], s=4, alpha=0.6, color="#c53030", label="high |return| day")
        ax.set_title(f"{name} headlines (n={int(mask.sum())})", fontsize=9)
        ax.set_xlabel("PC1")
        ax.legend(fontsize=7, markerscale=3)
    axes[0].set_ylabel("PC2")
    fig.suptitle(f"FinBERT headline embeddings, 2-D PCA fit on train headlines; high = |return| > {threshold:.3f}% (train upper quartile)", fontsize=9)
    return _save(fig, path)


def plot_coefficients(coefs: dict, path: Path, top_n: int = 8) -> Path:
    ids = list(coefs.keys())
    fig, axes = plt.subplots(1, len(ids), figsize=(4.2 * len(ids), 4.5))
    for ax, model_id in zip(np.atleast_1d(axes), ids):
        s = coefs[model_id]
        s = s[s != 0]
        sel = pd.concat([s.head(top_n), s.tail(top_n)])
        sel = sel[~sel.index.duplicated()].sort_values()
        colors = ["#c53030" if v < 0 else "#2f855a" for v in sel]
        ax.barh(sel.index, sel.values, color=colors)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_title(f"{model_id}", fontsize=10)
        ax.tick_params(labelsize=7)
    fig.suptitle("Standardized logistic-regression coefficients (final train+val fit); + pushes toward 'next day up'", fontsize=9)
    return _save(fig, path)


def plot_window_comparison(frame: pd.DataFrame, path: Path) -> Path:
    pivot = frame.pivot(index="model_id", columns="window", values="val_accuracy")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    pivot.plot(kind="bar", ax=ax, color=["#2b6cb0", "#dd6b20"])
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_ylim(0.4, 0.65)
    ax.set_ylabel("Best validation accuracy")
    ax.set_title("Same-day vs 3-day trailing text features (validation only)", fontsize=9)
    ax.legend(["same day (window=1)", "3-day trailing"], fontsize=8)
    return _save(fig, path)
