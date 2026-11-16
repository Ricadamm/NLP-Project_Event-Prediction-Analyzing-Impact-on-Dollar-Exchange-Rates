"""Method 1 - LDA topic modelling (non-contextual, interpretable).

CountVectorizer and LDA are fitted ONLY on headlines inside the fit window
(`fit_mask`); other headlines are merely transformed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

SEED = 42


def fit_lda(texts: pd.Series, fit_mask: np.ndarray, n_topics: int = 6, *, min_df: int = 5,
            max_df: float = 0.5, max_features: int = 3000, seed: int = SEED, max_iter: int = 30):
    fit_mask = np.asarray(fit_mask, dtype=bool)
    vec = CountVectorizer(stop_words="english", lowercase=True, min_df=min_df, max_df=max_df,
                          max_features=max_features, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X_fit = vec.fit_transform(texts[fit_mask])
    lda = LatentDirichletAllocation(n_components=n_topics, learning_method="batch", max_iter=max_iter,
                                    random_state=seed, evaluate_every=-1)
    lda.fit(X_fit)
    return vec, lda


def transform_topics(vec, lda, texts: pd.Series) -> np.ndarray:
    """Headline x topic probabilities (rows sum to 1). Headlines with no in-vocabulary
    token get the uniform distribution (LDA's own output for an empty document)."""
    probs = lda.transform(vec.transform(texts))
    return probs


def topic_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def top_words(vec, lda, n: int = 10) -> dict[int, list[str]]:
    terms = np.array(vec.get_feature_names_out())
    return {k: terms[np.argsort(comp)[::-1][:n]].tolist() for k, comp in enumerate(lda.components_)}


def representative_headlines(probs: np.ndarray, titles: pd.Series, dates: pd.Series, n: int = 3) -> dict[int, list[dict]]:
    out = {}
    for k in range(probs.shape[1]):
        idx = np.argsort(probs[:, k])[::-1][:n]
        out[k] = [{"date": str(pd.Timestamp(dates.iloc[i]).date()), "title": titles.iloc[i],
                   "prob": float(probs[i, k])} for i in idx]
    return out


def validation_perplexity(vec, lda, texts: pd.Series, mask: np.ndarray) -> float:
    return float(lda.perplexity(vec.transform(texts[np.asarray(mask, dtype=bool)])))
