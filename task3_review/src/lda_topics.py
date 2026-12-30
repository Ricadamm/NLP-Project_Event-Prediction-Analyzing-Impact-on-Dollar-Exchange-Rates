"""LDA topic modeling of CNBC headlines (Task 3, Method 1).

The CountVectorizer vocabulary and the LDA topic-word distributions are
*learned from data*, so both are fit only on headlines whose
`effective_trade_date` falls inside the fit window (train for tuning,
train+validation for the final model -- the same rule Task 2 applies to
TF-IDF/SVD). Every headline is then transformed with the fixed fit: applying
an already-fitted transform to later text is not leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Alphabetic tokens of length >= 2. Numbers ("2024", "10%") are dropped
# because they are mostly dates/figures that would form spurious "topics".
LDA_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"

DEFAULT_LDA_PARAMS = {
    "n_topics": 6,
    "min_df": 5,
    "max_df": 0.5,
    "max_features": 5000,
    "max_iter": 50,
    "random_state": 42,
}


@dataclass
class LDAResult:
    vectorizer: CountVectorizer
    lda: LatentDirichletAllocation
    doc_topic: np.ndarray        # (n_headlines, n_topics), rows sum to 1
    fit_mask: np.ndarray         # boolean, which headlines were used for fitting

    @property
    def n_topics(self) -> int:
        return self.doc_topic.shape[1]


def fit_lda(
    texts: pd.Series,
    fit_mask: pd.Series | np.ndarray,
    *,
    n_topics: int = 6,
    min_df: int = 5,
    max_df: float = 0.5,
    max_features: int = 5000,
    max_iter: int = 50,
    random_state: int = 42,
) -> LDAResult:
    """Fit CountVectorizer + LDA on `texts[fit_mask]`; infer topics for every row."""
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if fit_mask.sum() == 0:
        raise ValueError("fit_mask selects no headlines")
    texts = texts.fillna("").astype(str)

    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=LDA_TOKEN_PATTERN,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )
    counts_fit = vectorizer.fit_transform(texts[fit_mask])
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        max_iter=max_iter,
        random_state=random_state,
    )
    lda.fit(counts_fit)

    doc_topic = lda.transform(vectorizer.transform(texts))
    if not np.isfinite(doc_topic).all():
        raise FloatingPointError("Non-finite LDA document-topic output")
    return LDAResult(vectorizer=vectorizer, lda=lda, doc_topic=doc_topic, fit_mask=fit_mask)


def topic_columns(n_topics: int) -> list[str]:
    return [f"lda_topic_{k}" for k in range(n_topics)]


def headline_topic_frame(result: LDAResult, index: pd.Index | None = None) -> pd.DataFrame:
    """Per-headline topic probabilities + dominant topic + entropy (nats)."""
    columns = topic_columns(result.n_topics)
    frame = pd.DataFrame(result.doc_topic, columns=columns, index=index)
    frame["lda_dominant_topic"] = result.doc_topic.argmax(axis=1)
    p = np.clip(result.doc_topic, 1e-12, 1.0)
    frame["lda_topic_entropy"] = -(p * np.log(p)).sum(axis=1)
    return frame


def top_words(result: LDAResult, n_words: int = 10) -> dict[int, list[tuple[str, float]]]:
    """Highest-weight words per topic, with the normalized topic-word probability."""
    vocab = np.array(result.vectorizer.get_feature_names_out())
    topic_word = result.lda.components_ / result.lda.components_.sum(axis=1, keepdims=True)
    out = {}
    for k, row in enumerate(topic_word):
        order = np.argsort(row)[::-1][:n_words]
        out[k] = [(str(vocab[i]), float(row[i])) for i in order]
    return out


def representative_headlines(
    result: LDAResult, texts: pd.Series, n: int = 3, restrict_to_fit: bool = True
) -> dict[int, list[tuple[str, float]]]:
    """Headlines with the highest probability for each topic.

    By default only fit-window headlines are considered, so interpretation is
    based on the same text the topics were learned from.
    """
    texts = texts.reset_index(drop=True)
    eligible = np.where(result.fit_mask)[0] if restrict_to_fit else np.arange(len(texts))
    out = {}
    for k in range(result.n_topics):
        probs = result.doc_topic[eligible, k]
        order = eligible[np.argsort(probs)[::-1]]
        seen, picked = set(), []
        for i in order:
            title = texts.iloc[i]
            if title.lower() in seen:
                continue
            seen.add(title.lower())
            picked.append((title, float(result.doc_topic[i, k])))
            if len(picked) == n:
                break
        out[k] = picked
    return out


def heldout_perplexity(result: LDAResult, texts: pd.Series, mask: np.ndarray) -> float:
    """Perplexity of the fitted LDA on held-out headlines (lower is better)."""
    counts = result.vectorizer.transform(texts.fillna("").astype(str)[np.asarray(mask, dtype=bool)])
    return float(result.lda.perplexity(counts))
