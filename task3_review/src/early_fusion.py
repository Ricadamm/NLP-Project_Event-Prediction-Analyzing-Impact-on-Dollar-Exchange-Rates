"""Early fusion: X_combined = [X_financial, X_text] -> regularized logistic regression.

Text blocks are rebuilt for each *fit window* (train while tuning,
train+validation for the final refit), mirroring Task 2's TF-IDF/SVD rule:
CountVectorizer/LDA and daily PCA only ever see data up to `fit_end_date`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .daily_aggregation import daily_mean, fill_lda_neutral, fit_daily_pca, trailing_mean
from .lda_topics import LDAResult, fit_lda, topic_columns

VARIANTS = ("A", "B", "C1", "C2", "C3")
VARIANT_DESCRIPTIONS = {
    "A": "Financial only (Task 2 B2)",
    "B": "Financial + basic NLP (Task 2 M4: counts + LM tone + TF-IDF/SVD)",
    "C1": "Financial + LDA topics",
    "C2": "Financial + FinBERT embeddings (PCA)",
    "C3": "Financial + LDA + FinBERT",
}
NEWS_VOLUME_COLS = ["log_news_count", "has_news"]
TRAILING_WINDOW = 3


@dataclass
class TextBlock:
    """All Task 3 text features for one fit window, indexed by calendar date."""
    fit_end_date: pd.Timestamp
    frame: pd.DataFrame
    lda: LDAResult
    pca: object
    pca_info: dict
    lda_cols: list[str] = field(default_factory=list)
    finbert_cols: list[str] = field(default_factory=list)


def build_text_block(
    article_features: pd.DataFrame,
    headline_embeddings: np.ndarray,
    calendar: pd.Series,
    fit_end_date,
    *,
    lda_params: dict,
    n_pca: int = 16,
    window: int = TRAILING_WINDOW,
    random_state: int = 42,
) -> TextBlock:
    fit_end_date = pd.Timestamp(fit_end_date)
    texts = article_features["normalized_title"]
    dates = pd.to_datetime(article_features["effective_trade_date"])
    fit_mask = (dates <= fit_end_date).to_numpy()

    # --- LDA (fit on fit-window headlines only) --------------------------
    lda = fit_lda(texts, fit_mask, **lda_params)
    lda_cols = topic_columns(lda.n_topics)
    lda_daily = daily_mean(lda.doc_topic, dates, calendar, lda_cols)
    lda_daily = fill_lda_neutral(lda_daily, lda_cols)

    # --- FinBERT: daily mean embedding -> PCA fit on fit-window days -------
    emb_cols = [f"emb_{i}" for i in range(headline_embeddings.shape[1])]
    emb_daily = daily_mean(headline_embeddings, dates, calendar, emb_cols)
    cal_index = emb_daily.index
    pca, pca_scores, pca_info = fit_daily_pca(
        emb_daily, emb_cols, cal_index[cal_index <= fit_end_date], n_components=n_pca, random_state=random_state
    )
    finbert_cols = [c for c in pca_scores.columns if c.startswith("finbert_pca_")]

    frame = pd.concat(
        [lda_daily[lda_cols + ["article_count", "has_news"]], pca_scores[finbert_cols]], axis=1
    )
    frame = pd.concat(
        [frame, trailing_mean(frame, lda_cols, window), trailing_mean(frame, finbert_cols, window)], axis=1
    )
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise FloatingPointError("Non-finite text features")
    return TextBlock(fit_end_date, frame, lda, pca, pca_info, lda_cols, finbert_cols)


def attach_text_block(table: pd.DataFrame, block: TextBlock) -> pd.DataFrame:
    """Left-join the calendar-indexed text block onto the modeling table by date."""
    joined = block.frame.reindex(pd.DatetimeIndex(table["date"]))
    if joined.isna().any().any():
        raise ValueError("Some modeling-table dates are missing from the text block")
    working = table.reset_index(drop=True).copy()
    for column in joined.columns:
        working[column] = joined[column].to_numpy()
    # Task 1 counts and Task 3 article counts must agree on every date.
    if not (working["article_count"].to_numpy() == working["news_count"].to_numpy()).all():
        raise AssertionError("Task 3 article counts do not reconcile with Task 1 news_count")
    return working


def text_columns(variant: str, block: TextBlock, window: int) -> list[str]:
    suffix = "" if window in (0, 1, None) else f"_tw{window}"
    lda = [f"{c}{suffix}" for c in block.lda_cols]
    fin = [f"{c}{suffix}" for c in block.finbert_cols]
    if variant == "C1":
        return lda + NEWS_VOLUME_COLS
    if variant == "C2":
        return fin + NEWS_VOLUME_COLS
    if variant == "C3":
        return lda + fin + NEWS_VOLUME_COLS
    raise ValueError(variant)


def make_pipeline(logreg_params: dict, random_state: int = 42) -> Pipeline:
    """Imputer -> scaler -> logistic regression; all fitted on the fit rows only."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=2000, random_state=random_state, **logreg_params)),
    ])


def fit_predict(
    working: pd.DataFrame,
    feature_columns: list[str],
    fit_idx: np.ndarray,
    predict_idx: np.ndarray,
    logreg_params: dict,
    random_state: int = 42,
):
    X_fit = working.iloc[fit_idx][feature_columns].to_numpy(dtype=float)
    y_fit = working.iloc[fit_idx]["y"].to_numpy()
    X_pred = working.iloc[predict_idx][feature_columns].to_numpy(dtype=float)
    pipeline = make_pipeline(logreg_params, random_state)
    pipeline.fit(X_fit, y_fit)
    return pipeline, pipeline.predict(X_pred), pipeline.predict_proba(X_pred)[:, 1]


def standardized_coefficients(pipeline: Pipeline, feature_columns: list[str]) -> pd.Series:
    """Coefficients on standardized inputs (the scaler is inside the pipeline)."""
    coef = pipeline.named_steps["logreg"].coef_[0]
    return pd.Series(coef, index=feature_columns).sort_values()
