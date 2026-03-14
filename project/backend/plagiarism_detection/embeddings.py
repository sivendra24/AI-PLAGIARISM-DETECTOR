"""Sentence embedding service for semantic similarity."""

from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Lazy sentence-transformer wrapper used across plagiarism modules."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def preload(self) -> None:
        """Eagerly load the embedding model once at startup."""
        _ = self._get_model()

    def encode(self, sentences: List[str], batch_size: int = 32) -> np.ndarray:
        if not sentences:
            return np.empty((0, 384), dtype=np.float32)
        model = self._get_model()
        return model.encode(
            sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=max(1, batch_size),
        )
