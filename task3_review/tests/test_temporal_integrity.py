"""Temporal-integrity / leakage tests for the Task 3 staging code.

Run from the repository root:
    task3_review/.venv/bin/python -m pytest task3_review/tests -q
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest

from task3_review.src.daily_aggregation import daily_mean, fit_daily_pca, trailing_mean
from task3_review.src.lda_topics import fit_lda

REVIEW = ROOT / "task3_review"
EXPECTED = {
    "train": (825, "2021-09-29", "2025-02-24"),
    "validation": (176, "2025-02-26", "2025-11-24"),
    "test": (178, "2025-11-26", "2026-08-31"),
}


def _load(name, base):
    return pd.read_csv(base / "data" / "splits" / f"{name}.csv", parse_dates=["date"])


# ---------------------------------------------------------------- splits --

@pytest.mark.parametrize("name", list(EXPECTED))
def test_split_rows_and_dates_match_task2(name):
    rows, start, end = EXPECTED[name]
    df = _load(name, ROOT)
    assert len(df) == rows
    assert str(df["date"].min().date()) == start and str(df["date"].max().date()) == end
    assert df["date"].is_unique and df["date"].is_monotonic_increasing


@pytest.mark.parametrize("name", list(EXPECTED))
def test_staged_split_copy_is_identical(name):
    staged = REVIEW / "data" / "splits" / f"{name}.csv"
    if not staged.exists():
        pytest.skip("staged splits not created yet (run the ablation once)")
    assert staged.read_bytes() == (ROOT / "data" / "splits" / f"{name}.csv").read_bytes()


def test_no_overlap_and_purged_boundaries():
    tr, va, te = (_load(n, ROOT) for n in EXPECTED)
    assert tr["date"].max() < va["date"].min() and va["date"].max() < te["date"].min()
    all_dates = pd.concat([tr["date"], va["date"], te["date"]])
    assert all_dates.is_unique
    calendar = pd.read_csv(ROOT / "data/processed/cnbc_jisdor_daily.csv", parse_dates=["date"])["date"]
    for left, right in ((tr, va), (va, te)):
        gap = calendar[(calendar > left["date"].max()) & (calendar < right["date"].min())]
        assert len(gap) == 1, "exactly one purged trading day at each boundary"
        assert not gap.isin(all_dates).any()


@pytest.mark.parametrize("name", list(EXPECTED))
def test_target_is_strict_next_day_sign(name):
    df = _load(name, ROOT)
    assert (df["y"] == (df["next_return_pct"] > 0).astype(int)).all()
    # zero-return next days are class 0 (Task 2 policy)
    assert (df.loc[df["next_return_pct"] == 0, "y"] == 0).all()


def test_next_return_is_tomorrows_return():
    calendar = pd.read_csv(ROOT / "data/processed/cnbc_jisdor_daily.csv", parse_dates=["date"]).set_index("date")["return_pct"]
    nxt = calendar.shift(-1)
    for name in EXPECTED:
        df = _load(name, ROOT).set_index("date")
        assert np.allclose(df["next_return_pct"], nxt.reindex(df.index))
        assert np.allclose(df["ret_lag_0"], calendar.reindex(df.index))  # same-day return is a feature, not the target


# ------------------------------------------------------------ fitted parts --

def test_lda_vocabulary_learned_only_from_fit_rows():
    fit_docs = ["tariff trade war china tariff", "oil opec supply oil", "fed rate inflation fed"] * 3
    future_docs = ["zelenskyunique ceasefire zelenskyunique"] * 3
    texts = pd.Series(fit_docs + future_docs)
    mask = np.array([True] * len(fit_docs) + [False] * len(future_docs))
    res = fit_lda(texts, mask, n_topics=2, min_df=1, max_df=1.0, max_iter=5)
    vocab = set(res.vectorizer.vocabulary_)
    assert "zelenskyunique" not in vocab and "ceasefire" not in vocab
    assert res.doc_topic.shape == (len(texts), 2)  # future docs are still transformed


def test_pca_fit_ignores_post_window_days():
    cal = pd.date_range("2024-01-01", periods=40, freq="B")
    rng = np.random.default_rng(0)
    emb = pd.DataFrame(rng.normal(size=(40, 5)), index=cal, columns=[f"e{i}" for i in range(5)])
    emb.iloc[30:] += 1000.0  # extreme "future" values
    emb["has_news"] = 1
    emb["article_count"] = 1
    pca, scores, info = fit_daily_pca(emb, [f"e{i}" for i in range(5)], cal[:30], n_components=3)
    assert np.allclose(pca.mean_, emb.iloc[:30, :5].mean().to_numpy())
    assert info["n_fit_days"] == 30


def test_trailing_window_never_looks_ahead():
    cal = pd.date_range("2024-01-01", periods=10, freq="B")
    df = pd.DataFrame({"x": np.arange(10, dtype=float)}, index=cal)
    base = trailing_mean(df, ["x"], 3)
    changed = df.copy()
    changed.iloc[6:] = 999.0
    after = trailing_mean(changed, ["x"], 3)
    assert np.allclose(base.iloc[:6], after.iloc[:6])
    assert base["x_tw3"].iloc[5] == pytest.approx((3 + 4 + 5) / 3)


def test_daily_mean_rejects_dates_outside_calendar():
    cal = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    with pytest.raises(ValueError):
        daily_mean(np.ones((1, 2)), pd.Series(["2024-01-06"]), cal, ["a", "b"])


def test_headline_dates_are_on_jisdor_calendar():
    calendar = pd.read_csv(ROOT / "data/processed/cnbc_jisdor_daily.csv", parse_dates=["date"])["date"]
    art = pd.read_csv(ROOT / "data/interim/features/cnbc_headline_features.csv", usecols=["effective_trade_date"], parse_dates=["effective_trade_date"])
    assert art["effective_trade_date"].isin(calendar).all()


def test_recorded_leakage_checks_all_pass():
    path = REVIEW / "outputs/metrics/task3_results.json"
    if not path.exists():
        pytest.skip("experiment not run yet")
    import json
    res = json.loads(path.read_text())
    assert all(res["leakage_checks"].values())
    assert res["reproduction_vs_task2"]["same_test_dates"]
