"""Headline -> trading-day aggregation on the JISDOR master calendar.

News-to-market association uses Task 1's `effective_trade_date` only (never
the calendar publication date). Every JISDOR date is kept; no trading days
are synthesized.

No-news days (17 of 1,202 calendar days) get a documented *neutral* value
plus `has_news = 0`:
  * LDA topic means -> uniform 1/K (no evidence for any topic);
  * FinBERT PCA scores -> 0, i.e. the fit-window mean daily embedding
    (PCA is mean-centred on the fit window).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def daily_mean(
    matrix: np.ndarray,
    effective_dates: pd.Series,
    calendar: pd.Series,
    columns: list[str],
) -> pd.DataFrame:
    """Arithmetic mean of per-headline rows by effective trade date.

    Returns a frame indexed by every calendar date (sorted), with NaN rows on
    days without headlines, plus `article_count` and `has_news`.
    """
    dates = pd.to_datetime(pd.Series(effective_dates).reset_index(drop=True))
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values()
    if calendar.has_duplicates:
        raise ValueError("calendar has duplicate dates")
    unknown = ~dates.isin(calendar)
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} headlines map to dates outside the JISDOR calendar")

    frame = pd.DataFrame(np.asarray(matrix), columns=columns)
    frame["_date"] = dates.to_numpy()
    grouped = frame.groupby("_date")
    daily = grouped[columns].mean().reindex(calendar)
    daily["article_count"] = grouped.size().reindex(calendar).fillna(0).astype(int)
    daily["has_news"] = (daily["article_count"] > 0).astype(int)
    daily.index.name = "date"
    return daily


def fill_lda_neutral(daily: pd.DataFrame, topic_cols: list[str]) -> pd.DataFrame:
    out = daily.copy()
    out.loc[out["has_news"] == 0, topic_cols] = 1.0 / len(topic_cols)
    return out


def fit_daily_pca(
    daily_embeddings: pd.DataFrame,
    embedding_cols: list[str],
    fit_dates: pd.DatetimeIndex | pd.Series,
    n_components: int = 16,
    random_state: int = 42,
) -> tuple[PCA, pd.DataFrame, dict]:
    """Fit PCA on fit-window news days only; transform every calendar day.

    Returns (pca, scores_frame indexed like `daily_embeddings`, info).
    """
    fit_dates = pd.DatetimeIndex(pd.to_datetime(fit_dates))
    has_news = daily_embeddings["has_news"] == 1
    fit_rows = daily_embeddings.index.isin(fit_dates) & has_news.to_numpy()
    X_fit = daily_embeddings.loc[fit_rows, embedding_cols].to_numpy()

    max_valid = min(X_fit.shape[0], X_fit.shape[1])
    effective = min(n_components, max_valid)
    pca = PCA(n_components=effective, random_state=random_state, svd_solver="full")
    pca.fit(X_fit)

    names = [f"finbert_pca_{i + 1:02d}" for i in range(effective)]
    scores = pd.DataFrame(0.0, index=daily_embeddings.index, columns=names)
    X_news = daily_embeddings.loc[has_news, embedding_cols].to_numpy()
    scores.loc[has_news, names] = pca.transform(X_news)
    scores["has_news"] = daily_embeddings["has_news"].to_numpy()
    scores["article_count"] = daily_embeddings["article_count"].to_numpy()

    info = {
        "requested_components": n_components,
        "effective_components": effective,
        "adjusted": effective != n_components,
        "n_fit_days": int(fit_rows.sum()),
        "fit_window_last_date": str(fit_dates.max().date()),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "explained_variance_total": float(pca.explained_variance_ratio_.sum()),
    }
    return pca, scores, info


def trailing_mean(daily: pd.DataFrame, columns: list[str], window: int = 3) -> pd.DataFrame:
    """Trailing mean over the last `window` calendar *trading* days, t-window+1..t.

    Uses only rows at or before t (pandas rolling is right-aligned), so it never
    looks ahead. The first rows use the available days (min_periods=1).
    """
    if not daily.index.is_monotonic_increasing:
        raise ValueError("daily frame must be sorted by date")
    rolled = daily[columns].rolling(window=window, min_periods=1).mean()
    rolled.columns = [f"{c}_tw{window}" for c in columns]
    return rolled
