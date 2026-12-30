"""Frozen FinBERT headline embeddings (Task 3, Method 2).

`ProsusAI/finbert` is used purely as a pretrained feature extractor:
evaluation mode, no gradients, no fine-tuning. Its weights were learned by
its authors on external corpora, so they carry no information about this
project's validation/test labels. What *is* fitted on this dataset (daily
PCA) lives in `daily_aggregation.py` and respects the fit window.

Pooling (attention-mask-aware mean over the final hidden states):

    e_i = sum_t m_it * h_it / max(sum_t m_it, eps)

where h_it is the last-layer hidden state of token t in headline i and
m_it in {0, 1} is the attention mask, so padding never contributes.
[CLS] and [SEP] are real (mask = 1) tokens and are included.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_NAME = "ProsusAI/finbert"
DEFAULT_MAX_LENGTH = 64
DEFAULT_BATCH_SIZE = 16


def masked_mean_pool(last_hidden_state, attention_mask):
    """Mean of token vectors where attention_mask == 1. Works on torch tensors."""
    import torch

    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def resolve_device(preference: str = "cpu"):
    """'cpu' (default, deterministic reference), 'cuda', 'mps' or 'auto'."""
    import torch

    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


def load_finbert(model_name: str = MODEL_NAME, device: str = "cpu"):
    from transformers import AutoModel, AutoTokenizer
    import torch

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # AutoModel loads the BERT encoder only; the sentiment classification head
    # in the checkpoint is intentionally unused (we want representations).
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dev = resolve_device(device)
    model.to(dev)
    return tokenizer, model, dev


def truncation_stats(tokenizer, texts: list[str], max_length: int) -> dict:
    """Token-length statistics *before* truncation (incl. [CLS]/[SEP])."""
    lengths = np.array([len(ids) for ids in tokenizer(list(texts), add_special_tokens=True, truncation=False)["input_ids"]])
    return {
        "max_length": int(max_length),
        "n_texts": int(len(lengths)),
        "token_length_mean": float(lengths.mean()),
        "token_length_p95": float(np.percentile(lengths, 95)),
        "token_length_max": int(lengths.max()),
        "n_truncated": int((lengths > max_length).sum()),
        "share_truncated": float((lengths > max_length).mean()),
    }


def encode_texts(
    texts: list[str],
    tokenizer,
    model,
    device,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_every: int = 0,
) -> np.ndarray:
    """Return an (n_texts, hidden_size) float32 array of masked-mean embeddings."""
    import torch

    if model.training:
        raise RuntimeError("FinBERT must be in eval mode (frozen feature extractor)")
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            pooled = masked_mean_pool(hidden, encoded["attention_mask"])
            outputs.append(pooled.float().cpu().numpy())
            if progress_every and (start // batch_size) % progress_every == 0:
                print(f"  encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    embeddings = np.vstack(outputs).astype(np.float32)
    if not np.isfinite(embeddings).all():
        raise FloatingPointError("Non-finite FinBERT embeddings")
    return embeddings


def _fingerprint(texts: list[str], model_name: str, max_length: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{model_name}|{max_length}|masked_mean|last_hidden_state\n".encode())
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def load_or_compute_embeddings(
    texts: list[str],
    cache_dir: str | Path,
    *,
    model_name: str = MODEL_NAME,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cpu",
    force: bool = False,
) -> tuple[np.ndarray, dict]:
    """Cached FinBERT encoding. The cache is invalidated if texts/model/max_length change."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / "finbert_headline_embeddings.npy"
    meta_path = cache_dir / "finbert_headline_embeddings.json"
    fingerprint = _fingerprint(texts, model_name, max_length)

    if not force and emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") == fingerprint:
            embeddings = np.load(emb_path)
            if embeddings.shape[0] == len(texts):
                meta["loaded_from_cache"] = True
                return embeddings, meta

    import time
    import torch
    import transformers

    tokenizer, model, dev = load_finbert(model_name, device)
    stats = truncation_stats(tokenizer, texts, max_length)
    started = time.time()
    embeddings = encode_texts(texts, tokenizer, model, dev, max_length=max_length, batch_size=batch_size, progress_every=100)
    meta = {
        "fingerprint": fingerprint,
        "model_name": model_name,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_lowercase": bool(getattr(tokenizer, "do_lower_case", False)),
        "max_length": max_length,
        "batch_size": batch_size,
        "device": str(dev),
        "pooling": "attention-mask-aware mean over last_hidden_state (incl. [CLS]/[SEP])",
        "embedding_dim": int(embeddings.shape[1]),
        "n_texts": int(embeddings.shape[0]),
        "truncation": stats,
        "gradients": "disabled (torch.inference_mode, requires_grad=False, model.eval())",
        "fine_tuned": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "encode_seconds": round(time.time() - started, 1),
        "loaded_from_cache": False,
    }
    np.save(emb_path, embeddings)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return embeddings, meta
