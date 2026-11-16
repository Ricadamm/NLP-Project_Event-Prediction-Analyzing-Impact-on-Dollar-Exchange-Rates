"""Headline-level features -> one row per JISDOR trading day.

Association between news and market day is ALWAYS `effective_trade_date`
(Task 1's 15:00-WIB-cutoff alignment); never the calendar publication date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_daily_mean(matrix: np.ndarray, effective_dates: pd.Series, prefix: str,
                         suffix: str = "") -> pd.DataFrame:
    """Arithmetic mean of headline vectors per effective_trade_date.

    Returns a frame indexed by date with columns f"{prefix}{j}{suffix}" (j from 0).
    """
    matrix = np.asarray(matrix)
    cols = [f"{prefix}{j}{suffix}" for j in range(matrix.shape[1])]
    frame = pd.DataFrame(matrix, columns=cols)
    frame["date"] = pd.to_datetime(effective_dates).to_numpy()
    out = frame.groupby("date")[cols].mean()
    out.index = pd.DatetimeIndex(out.index)
    return out


def trailing_mean(daily: pd.DataFrame, calendar: pd.DatetimeIndex, window: int = 3) -> pd.DataFrame:
    """Trailing mean over the last `window` trading days INCLUDING day t.

    Computed on the full JISDOR calendar (so early modelling rows can see
    pre-warm-up days). Only days >= t-window+1 contribute -> no future info.
    No-news days are NaN and are skipped by the mean (min_periods=1).
    """
    full = daily.reindex(calendar)
    return full.rolling(window, min_periods=1).mean()


def reindex_with_neutral(daily: pd.DataFrame, dates: pd.Series, neutral) -> pd.DataFrame:
    """Align to the modelling-table dates; no-news days get a documented neutral value.

    `neutral` is a scalar or a per-column array (e.g. 1/K for LDA topic means,
    0 for PCA scores = the training-mean embedding).
    """
    out = daily.reindex(pd.DatetimeIndex(dates))
    neutral = np.broadcast_to(np.asarray(neutral, dtype=float), (out.shape[1],))
    for j, c in enumerate(out.columns):
        out[c] = out[c].fillna(neutral[j])
    out.index = range(len(out))
    return out


def has_news_indicator(news_count: pd.Series) -> pd.Series:
    return (news_count.to_numpy() > 0).astype(int)
