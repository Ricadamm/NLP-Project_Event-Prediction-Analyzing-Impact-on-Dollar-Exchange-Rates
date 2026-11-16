"""Method 2 - frozen FinBERT contextual embeddings.

ProsusAI/finbert is used as a fixed feature extractor: eval mode, no gradients,
no fine-tuning. One 768-d vector per headline via attention-mask-aware mean pooling:

    e = sum_t m_t * h_t / sum_t m_t        (h_t = last hidden state, m_t = attention mask)

Weights are downloaded to the Hugging Face cache (outside the repo).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

MODEL_NAME = "ProsusAI/finbert"
MAX_LENGTH = 64
SEED = 42


def masked_mean_pool(last_hidden_state, attention_mask):
    """Attention-mask-aware mean over tokens (torch tensors)."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def embed_headlines(texts: list[str], cache_prefix: Path, *, model_name: str = MODEL_NAME,
                    batch_size: int = 16, max_length: int = MAX_LENGTH, device: str | None = None):
    """Return (embeddings [n, 768], metadata dict). Cached as .npy + .json."""
    cache_prefix = Path(cache_prefix)
    npy, meta_path = cache_prefix.with_suffix(".npy"), cache_prefix.with_suffix(".json")
    if npy.exists() and meta_path.exists():
        emb = np.load(npy)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if emb.shape[0] == len(texts) and meta.get("n_texts") == len(texts):
            return emb, meta

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    chunks, truncated, lengths = [], 0, []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [t if isinstance(t, str) and t else " " for t in texts[i:i + batch_size]]
            full = tok(batch, truncation=False, add_special_tokens=True)["input_ids"]
            lengths.extend(len(x) for x in full)
            truncated += sum(len(x) > max_length for x in full)
            enc = tok(batch, truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(device)
            out = model(**enc).last_hidden_state
            chunks.append(masked_mean_pool(out, enc["attention_mask"]).cpu().numpy())
    emb = np.vstack(chunks).astype(np.float32)
    meta = {
        "model": model_name,
        "revision": getattr(model.config, "_commit_hash", None),
        "tokenizer": type(tok).__name__,
        "max_length": max_length,
        "pooling": "attention-mask-aware mean of last hidden state",
        "dim": int(emb.shape[1]),
        "device": device,
        "batch_size": batch_size,
        "n_texts": len(texts),
        "n_truncated": int(truncated),
        "pct_truncated": float(100 * truncated / max(len(texts), 1)),
        "token_len_mean": float(np.mean(lengths)),
        "token_len_max": int(np.max(lengths)),
        "fine_tuned": False,
        "gradients": "disabled (torch.no_grad, requires_grad=False)",
        "seed": SEED,
    }
    cache_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, emb)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return emb, meta


def fit_daily_pca(daily_emb: pd.DataFrame, fit_dates_mask: np.ndarray, n_components: int = 16, seed: int = SEED):
    """PCA fitted on training-window daily embeddings only. Returns (pca, n_used)."""
    X = daily_emb.to_numpy()[np.asarray(fit_dates_mask, dtype=bool)]
    n_used = int(min(n_components, X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=n_used, random_state=seed).fit(X)
    return pca, n_used


def apply_pca(pca, daily_emb: pd.DataFrame) -> pd.DataFrame:
    Z = pca.transform(daily_emb.to_numpy())
    return pd.DataFrame(Z, index=daily_emb.index, columns=[f"finbert_pca_{j + 1:02d}" for j in range(Z.shape[1])])
