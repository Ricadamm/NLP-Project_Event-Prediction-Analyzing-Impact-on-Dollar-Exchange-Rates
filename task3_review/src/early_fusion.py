"""Early fusion: X = [X_financial, X_text] -> regularised logistic regression.

Text representations are (re)fitted for a given fit window (train for tuning,
train+val for the final refit) and applied unchanged to later rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .daily_aggregation import aggregate_daily_mean, has_news_indicator, reindex_with_neutral, trailing_mean
from .finbert_embeddings import apply_pca, fit_daily_pca
from .lda_topics import fit_lda, transform_topics

SEED = 42
C_GRID = [0.01, 0.1, 1.0, 10.0]
VOLUME_COLS = ["log_news_count", "has_news"]
C3_PCA_COMPONENTS = 8  # compact combined model (pre-specified, not tuned)


def lda_cols(k: int) -> list[str]:
    return [f"lda_topic_{i}_mean" for i in range(k)]


def pca_cols(n: int) -> list[str]:
    return [f"finbert_pca_{j + 1:02d}" for j in range(n)]


def variant_columns(variant: str, price_cols: list[str], n_topics: int, n_pca: int) -> list[str]:
    if variant == "A":
        return list(price_cols)
    if variant == "C1":
        return price_cols + VOLUME_COLS + lda_cols(n_topics)
    if variant == "C2":
        return price_cols + VOLUME_COLS + pca_cols(n_pca)
    if variant == "C3":
        return price_cols + VOLUME_COLS + lda_cols(n_topics) + pca_cols(min(C3_PCA_COMPONENTS, n_pca))
    raise ValueError(variant)


def build_text_block(*, dates: pd.Series, news_count: pd.Series, calendar: pd.DatetimeIndex,
                     hl_dates: pd.Series, hl_texts: pd.Series, emb: np.ndarray, fit_end_date,
                     n_topics: int = 6, n_pca: int = 16, window: int = 1, seed: int = SEED):
    """Daily text features for every row of `dates`; all learned parts fit on headlines with
    effective_trade_date <= fit_end_date. Returns (block DataFrame, artifacts dict)."""
    hl_dates = pd.to_datetime(hl_dates).reset_index(drop=True)
    hl_texts = hl_texts.reset_index(drop=True)
    fit_end = pd.Timestamp(fit_end_date)
    fit_mask = (hl_dates <= fit_end).to_numpy()
    assert fit_mask.any() and hl_dates[fit_mask].max() <= fit_end, "fit window leaks past fit_end_date"

    vec, lda = fit_lda(hl_texts, fit_mask, n_topics, seed=seed)
    probs = transform_topics(vec, lda, hl_texts)
    daily_lda = aggregate_daily_mean(probs, hl_dates, "lda_topic_", "_mean")

    daily_emb = aggregate_daily_mean(emb, hl_dates, "e")
    pca_fit_mask = (daily_emb.index <= fit_end)
    assert daily_emb.index[pca_fit_mask].max() <= fit_end, "PCA fit window leaks"
    pca, n_used = fit_daily_pca(daily_emb, pca_fit_mask, n_pca, seed)
    daily_pca = apply_pca(pca, daily_emb)

    if window > 1:
        daily_lda = trailing_mean(daily_lda, calendar, window)
        daily_pca = trailing_mean(daily_pca, calendar, window)

    lda_block = reindex_with_neutral(daily_lda, dates, 1.0 / n_topics)   # neutral = uniform topic mix
    pca_block = reindex_with_neutral(daily_pca, dates, 0.0)              # neutral = train-mean embedding
    block = pd.concat([lda_block, pca_block], axis=1)
    block["log_news_count"] = np.log1p(news_count.to_numpy())
    block["has_news"] = has_news_indicator(news_count)
    art = {"vec": vec, "lda": lda, "pca": pca, "n_pca_used": n_used, "headline_probs": probs,
           "fit_mask": fit_mask, "daily_lda": daily_lda, "daily_pca": daily_pca}
    return block, art


def make_pipeline(C: float, seed: int = SEED) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed)),
    ])


def fit_predict(X: pd.DataFrame, y: np.ndarray, fit_idx, pred_idx, C: float):
    pipe = make_pipeline(C)
    pipe.fit(X.iloc[fit_idx].to_numpy(), y[fit_idx])
    Xp = X.iloc[pred_idx].to_numpy()
    return pipe, pipe.predict(Xp), pipe.predict_proba(Xp)[:, 1]


def tune_C(X: pd.DataFrame, y: np.ndarray, train_idx, val_idx, grid=C_GRID):
    """Select C on validation by (accuracy, macro-F1). Ascending C + strict '>' => ties go to the
    stronger regularisation."""
    records, best = [], None
    for C in grid:
        _, pred, _ = fit_predict(X, y, train_idx, val_idx, C)
        acc, f1 = accuracy_score(y[val_idx], pred), f1_score(y[val_idx], pred, average="macro")
        rec = {"C": C, "val_accuracy": float(acc), "val_macro_f1": float(f1)}
        records.append(rec)
        if best is None or (acc, f1) > (best["val_accuracy"], best["val_macro_f1"]):
            best = rec
    return best, records


def standardized_coefficients(pipe: Pipeline, columns: list[str]) -> pd.DataFrame:
    coef = pipe.named_steps["logreg"].coef_[0]
    return pd.DataFrame({"feature": columns, "coef": coef}).sort_values("coef", key=np.abs, ascending=False)
