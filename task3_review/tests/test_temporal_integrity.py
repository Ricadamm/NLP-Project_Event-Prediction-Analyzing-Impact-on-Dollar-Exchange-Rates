"""Leakage / temporal-integrity tests. Run from task3_review/:  python -m pytest tests -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.daily_aggregation import aggregate_daily_mean, trailing_mean
from src.early_fusion import build_text_block
from src.lda_topics import fit_lda

SPLITS = Path(__file__).resolve().parents[1] / "data/splits"
EXPECTED = {"train": (825, "2021-09-29", "2025-02-24"), "validation": (176, "2025-02-26", "2025-11-24"),
            "test": (178, "2025-11-26", "2026-08-31")}


@pytest.mark.skipif(not (SPLITS / "train.csv").exists(), reason="split files not staged")
def test_split_files_match_task2_summary():
    dfs = {n: pd.read_csv(SPLITS / f"{n}.csv", parse_dates=["date"]) for n in EXPECTED}
    for n, (rows, start, end) in EXPECTED.items():
        d = dfs[n]
        assert len(d) == rows and d.date.is_unique
        assert str(d.date.min().date()) == start and str(d.date.max().date()) == end
        assert (d.y == (d.next_return_pct > 0).astype(int)).all()      # target = sign(next return), ties -> 0
    assert dfs["train"].date.max() < dfs["validation"].date.min() and dfs["validation"].date.max() < dfs["test"].date.min()
    allv = pd.concat(dfs.values())
    assert allv.date.is_unique                                          # no date in two splits
    # purge: the day after each boundary-end is absent from every split
    for purged in ("2025-02-25", "2025-11-25"):
        assert pd.Timestamp(purged) not in set(allv.date)


def _toy():
    rng = np.random.default_rng(0)
    words = ["war", "oil", "tariff", "fed", "rate", "ukraine", "china", "trade", "stocks", "sanction", "bank", "gas"]
    dates = pd.bdate_range("2022-01-03", periods=60)
    hl_dates = pd.Series(np.repeat(dates, 3))
    texts = pd.Series([" ".join(rng.choice(words, 5)) for _ in range(len(hl_dates))])
    return dates, hl_dates, texts


def test_lda_vocabulary_ignores_non_fit_headlines():
    dates, hl_dates, texts = _toy()
    texts = texts.copy()
    late = (hl_dates > dates[39]).to_numpy()
    texts[late] = "zzfuture zzfuture zzfuture zzfuture"             # words that exist only in the future
    vec, _ = fit_lda(texts, ~late, 3, min_df=1, max_df=1.0)
    assert "zzfuture" not in set(vec.get_feature_names_out())


def test_future_headlines_do_not_change_fitted_features_in_fit_window():
    dates, hl_dates, texts = _toy()
    emb = np.random.default_rng(1).normal(size=(len(texts), 20))
    kw = dict(dates=pd.Series(dates), news_count=pd.Series(3, index=range(len(dates))),
              calendar=pd.DatetimeIndex(dates), hl_dates=hl_dates, n_pca=4)
    fit_end = dates[39]
    b1, _ = build_text_block(hl_texts=texts, emb=emb, fit_end_date=fit_end, n_topics=3, **kw)
    texts2, emb2 = texts.copy(), emb.copy()
    late = (hl_dates > fit_end).to_numpy()
    texts2[late] = "alpha beta gamma"; emb2[late] += 50.0            # corrupt the future
    b2, _ = build_text_block(hl_texts=texts2, emb=emb2, fit_end_date=fit_end, n_topics=3, **kw)
    early = np.where(dates <= fit_end)[0]
    # rows inside the fit window depend only on fit-window data -> identical
    pd.testing.assert_frame_equal(b1.iloc[early].reset_index(drop=True), b2.iloc[early].reset_index(drop=True))


def test_trailing_mean_uses_only_past_and_present():
    dates = pd.bdate_range("2022-01-03", periods=10)
    daily = pd.DataFrame({"x": np.arange(10, dtype=float)}, index=dates)
    out = trailing_mean(daily, pd.DatetimeIndex(dates), 3)
    assert out["x"].iloc[5] == np.mean([3, 4, 5])
    daily2 = daily.copy(); daily2.iloc[7:] = 999.0                  # change the future
    assert trailing_mean(daily2, pd.DatetimeIndex(dates), 3)["x"].iloc[:7].equals(out["x"].iloc[:7])


def test_aggregation_uses_effective_date_not_publication_date():
    m = np.array([[1.0], [3.0], [10.0]])
    eff = pd.Series(pd.to_datetime(["2022-01-04", "2022-01-04", "2022-01-05"]))
    d = aggregate_daily_mean(m, eff, "f")
    assert d.loc["2022-01-04", "f0"] == 2.0 and d.loc["2022-01-05", "f0"] == 10.0
