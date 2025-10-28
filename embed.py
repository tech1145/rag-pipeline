#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import List
import threading

# Must match your ingest model (1024-dim, cosine)
_MODEL_NAME = "BAAI/bge-large-en-v1.5"

_model = None
_lock = threading.Lock()

def _get_model():
    """Lazy-load SentenceTransformer; prefer CUDA if available."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
                _model = SentenceTransformer(_MODEL_NAME, device=device)
    return _model

def embed_query(text: str) -> List[float]:
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=True)[0]
    if len(vec) != 1024:
        raise RuntimeError(
            f"Unexpected embedding size {len(vec)} (expected 1024) for {_MODEL_NAME}"
        )
    return [float(x) for x in vec]
