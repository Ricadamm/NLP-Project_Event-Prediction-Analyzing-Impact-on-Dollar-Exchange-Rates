"""Feature-shape and small-data smoke tests for the Task 3 staging code."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest

from task3_review.src.daily_aggregation import daily_mean, fill_lda_neutral, fit_daily_pca
from task3_review.src.early_fusion import attach_text_block, build_text_block, make_pipeline, text_columns
from task3_review.src.lda_topics import fit_lda, headline_topic_frame, top_words

REVIEW = ROOT / "task3_review"


def _toy_corpus(n_days=30, per_day=4, seed=0):
    rng = np.random.default_rng(seed)
    vocab = [["tariff", "trade", "china", "export"], ["oil", "opec", "supply", "crude"],
             ["fed", "rate", "inflation", "hike"], ["war", "missile", "ukraine", "russia"]]
    cal = pd.date_range("2024-01-01", periods=n_days, freq="B")
    rows = []
    for d in cal[:-2]:  # last two calendar days have no news
        for _ in range(per_day):
            topic = vocab[rng.integers(0, 4)]
            rows.append({"effective_trade_date": d, "normalized_title": " ".join(rng.choice(topic, 5)) + " markets news"})
    return pd.DataFrame(rows), pd.Series(cal)


def test_masked_mean_pool_ignores_padding():
    torch = pytest.importorskip("torch")
    from task3_review.src.finbert_embeddings import masked_mean_pool
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]],
                           [[2.0, 4.0], [0.0, 0.0], [0.0, 0.0]]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    out = masked_mean_pool(hidden, mask)
    assert out.shape == (2, 2)
    assert torch.allclose(out, torch.tensor([[2.0, 2.0], [2.0, 4.0]]))


def test_lda_shapes_and_probabilities():
    art, _ = _toy_corpus()
    res = fit_lda(art["normalized_title"], np.ones(len(art), bool), n_topics=4, min_df=1, max_df=0.9, max_iter=10)
    assert res.doc_topic.shape == (len(art), 4)
    assert np.allclose(res.doc_topic.sum(1), 1.0)
    frame = headline_topic_frame(res)
    assert list(frame.columns[-2:]) == ["lda_dominant_topic", "lda_topic_entropy"]
    assert (frame["lda_topic_entropy"] <= np.log(4) + 1e-9).all()
    assert all(len(w) == 10 or len(w) == len(res.vectorizer.vocabulary_) for w in top_words(res, 10).values())


def test_daily_mean_keeps_every_calendar_day():
    art, cal = _toy_corpus()
    m = np.random.default_rng(1).random((len(art), 3))
    daily = daily_mean(m, art["effective_trade_date"], cal, ["a", "b", "c"])
    assert len(daily) == len(cal)
    assert daily["has_news"].sum() == len(cal) - 2
    assert daily["article_count"].sum() == len(art)
    assert daily.loc[daily["has_news"] == 0, ["a", "b", "c"]].isna().all().all()
    filled = fill_lda_neutral(daily, ["a", "b", "c"])
    assert np.allclose(filled.loc[filled["has_news"] == 0, ["a", "b", "c"]], 1 / 3)


def test_pca_component_adjustment_when_too_few_days():
    cal = pd.date_range("2024-01-01", periods=10, freq="B")
    emb = pd.DataFrame(np.random.default_rng(2).normal(size=(10, 20)), index=cal, columns=[f"e{i}" for i in range(20)])
    emb["has_news"], emb["article_count"] = 1, 1
    _, scores, info = fit_daily_pca(emb, [f"e{i}" for i in range(20)], cal[:6], n_components=16)
    assert info["effective_components"] == 6 and info["adjusted"]
    assert len([c for c in scores.columns if c.startswith("finbert_pca_")]) == 6


def test_build_text_block_and_fusion_smoke():
    art, cal = _toy_corpus()
    emb = np.random.default_rng(3).normal(size=(len(art), 24)).astype(np.float32)
    block = build_text_block(art, emb, cal, cal.iloc[19], lda_params={"n_topics": 4, "min_df": 1, "max_df": 0.9, "max_iter": 5},
                             n_pca=16)
    assert len(block.frame) == len(cal)
    assert block.lda_cols == [f"lda_topic_{k}" for k in range(4)]
    assert len(block.finbert_cols) == 16
    for col in block.lda_cols + block.finbert_cols:
        assert f"{col}_tw3" in block.frame.columns
    # a minimal modeling table on the same calendar
    table = pd.DataFrame({"date": cal, "news_count": block.frame["article_count"].to_numpy(),
                          "log_news_count": np.log1p(block.frame["article_count"].to_numpy()),
                          "ret_lag_0": np.random.default_rng(4).normal(size=len(cal))})
    table["y"] = (np.arange(len(cal)) % 2).astype(int)
    working = attach_text_block(table, block)
    for variant, n_text in (("C1", 4 + 2), ("C2", 16 + 2), ("C3", 4 + 16 + 2)):
        cols = ["ret_lag_0"] + text_columns(variant, block, 1)
        assert len(cols) == 1 + n_text
        assert len(text_columns(variant, block, 3)) == n_text
        pipe = make_pipeline({"C": 1.0, "penalty": "l2", "class_weight": None, "solver": "lbfgs"})
        pipe.fit(working.iloc[:20][cols].to_numpy(float), working.iloc[:20]["y"])
        assert pipe.predict_proba(working.iloc[20:][cols].to_numpy(float)).shape == (len(cal) - 20, 2)


def test_experiment_outputs_shapes_if_present():
    matrix = REVIEW / "outputs/metrics/ablation_matrix.csv"
    preds = REVIEW / "outputs/metrics/task3_test_predictions.csv"
    if not matrix.exists():
        pytest.skip("experiment not run yet")
    m = pd.read_csv(matrix)
    p = pd.read_csv(preds)
    assert list(m["model"]) == ["A", "B", "C1", "C2", "C3"]
    assert len(p) == 178 and p["date"].is_unique
    for v in m["model"]:
        assert p[f"{v}_proba"].between(0, 1).all()
