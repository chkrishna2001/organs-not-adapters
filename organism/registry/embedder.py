"""Frozen semantic embedder for the registry's two-stage routing.

[LOCKED] per ORGANISM-SPEC.md section 6: the embedder is never fine-tuned, for
the same claim-cleanliness reason the frozen core is never fine-tuned.
"""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

EMBEDDER_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None  # lazy singleton, loaded once per process


def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDER_MODEL_NAME)
        _model.eval()
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """L2-normalized embeddings, so a dot product between two rows equals
    cosine similarity."""
    model = get_embedder()
    with torch.no_grad():
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return vectors
