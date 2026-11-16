import numpy as np
import pandas as pd

from src.daily_aggregation import has_news_indicator, reindex_with_neutral
from src.early_fusion import build_text_block, lda_cols, make_pipeline, pca_cols, variant_columns
from src.evaluation import classification_metrics, mcnemar_paired, paired_accuracy_diff_ci
from src.finbert_embeddings import masked_mean_pool


def test_variant_column_counts():
    price = [f"p{i}" for i in range(13)]
    assert len(variant_columns("A", price, 6, 16)) == 13
    assert len(variant_columns("C1", price, 6, 16)) == 13 + 2 + 6
    assert len(variant_columns("C2", price, 6, 16)) == 13 + 2 + 16
    assert len(variant_columns("C3", price, 6, 16)) == 13 + 2 + 6 + 8


def test_block_shape_and_no_news_neutral():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2022-01-03", periods=30)
    news_dates = dates[[i for i in range(30) if i not in (10, 11)]]       # two no-news days
    hl_dates = pd.Series(np.repeat(news_dates, 2))
    words = ["war", "oil", "tariff", "fed", "rate", "china", "trade", "bank"]
    texts = pd.Series([" ".join(rng.choice(words, 4)) for _ in range(len(hl_dates))])
    emb = rng.normal(size=(len(hl_dates), 12))
    nc = pd.Series([0 if i in (10, 11) else 2 for i in range(30)])
    blk, art = build_text_block(dates=pd.Series(dates), news_count=nc, calendar=pd.DatetimeIndex(dates),
                                hl_dates=hl_dates, hl_texts=texts, emb=emb, fit_end_date=dates[20],
                                n_topics=3, n_pca=4)
    assert len(blk) == 30                                              # every calendar day retained
    assert all(c in blk for c in lda_cols(3) + pca_cols(4) + ["log_news_count", "has_news"])
    assert blk["has_news"].tolist() == [int(x > 0) for x in nc]
    assert np.allclose(blk.loc[10, lda_cols(3)].to_numpy(), 1 / 3)     # neutral topic mix
    assert np.allclose(blk.loc[10, pca_cols(4)].to_numpy(), 0.0)       # neutral = train-mean embedding
    assert np.allclose(blk.loc[0, lda_cols(3)].sum(), 1.0)             # topic means sum to 1


def test_pca_components_reduced_when_too_few_days():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2022-01-03", periods=8)
    hl_dates = pd.Series(np.repeat(dates, 4))
    w = ["war", "oil", "trade", "bank", "fed", "gas"]            # each word in ~1/3 of docs: passes min_df=5 / max_df=0.5
    texts = pd.Series([f"{w[i % 6]} {w[(i % 6 + 1 + (i // 6) % 5) % 6]}" for i in range(len(hl_dates))])
    blk, art = build_text_block(dates=pd.Series(dates), news_count=pd.Series(4, index=range(8)), calendar=pd.DatetimeIndex(dates),
                                hl_dates=hl_dates, hl_texts=texts, emb=rng.normal(size=(32, 30)), fit_end_date=dates[5],
                                n_topics=2, n_pca=16)
    assert art["n_pca_used"] == 5                                      # 6 fit days -> at most 5 components


def test_masked_mean_pool_ignores_padding():
    import torch
    h = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    m = torch.tensor([[1, 1, 0]])
    assert masked_mean_pool(h, m).tolist() == [[2.0, 2.0]]


def test_pipeline_and_metrics_smoke():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 5)); X[3, 2] = np.nan
    y = (rng.random(80) > 0.5).astype(int)
    p = make_pipeline(1.0).fit(X, y)
    pred = p.predict(X)
    m = classification_metrics(y, pred)
    assert set(["accuracy", "macro_f1", "precision_up", "recall_up", "balanced_accuracy", "mcc", "confusion_matrix"]) <= set(m)
    assert mcnemar_paired(y, pred, pred)["p_value"] == 1.0
    ci = paired_accuracy_diff_ci(y, pred, 1 - pred, n_resamples=50)
    assert ci["ci_low"] <= ci["ci_high"]
    assert has_news_indicator(pd.Series([0, 3])).tolist() == [0, 1]
