"""384-dimensional embeddings for Parts C-E.

Default behaviour attempts the assignment's MiniLM model. If it is unavailable
(e.g. first run without internet), the code uses a deterministic hashing fallback
so offline checks can still execute. Set SWIGGY_EMBEDDING_BACKEND=minilm to require
MiniLM and fail loudly rather than silently falling back, or set it to hashing to
force the offline option.
"""
from __future__ import annotations

import os
import warnings
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL = None
_MODEL_LOAD_ERROR = None


class Embedder:
    """Encode text with MiniLM (preferred) or explicit deterministic fallback."""

    def __init__(self):
        global _MODEL, _MODEL_LOAD_ERROR
        requested = os.getenv("SWIGGY_EMBEDDING_BACKEND", "auto").strip().lower()
        if requested not in {"auto", "minilm", "hashing"}:
            raise ValueError("SWIGGY_EMBEDDING_BACKEND must be auto, minilm, or hashing")
        self.model = None
        self.backend = "hashing"
        if requested == "hashing":
            return
        try:
            if _MODEL is None:
                from sentence_transformers import SentenceTransformer
                _MODEL = SentenceTransformer(MODEL_NAME)
            self.model = _MODEL
            self.backend = "minilm"
        except Exception as exc:
            _MODEL_LOAD_ERROR = exc
            if requested == "minilm":
                raise RuntimeError(
                    f"Could not load {MODEL_NAME}. Install sentence-transformers and ensure internet access for the first download."
                ) from exc
            warnings.warn(
                f"MiniLM could not be loaded ({type(exc).__name__}: {exc}). "
                "Using the documented 384-dimensional hashing fallback. "
                "Set SWIGGY_EMBEDDING_BACKEND=minilm to require MiniLM.",
                RuntimeWarning,
                stacklevel=2,
            )

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(text) for text in texts]
        if self.model is not None:
            vectors = np.asarray(
                self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=False),
                dtype=np.float32,
            )
        else:
            from sklearn.feature_extraction.text import HashingVectorizer
            vectorizer = HashingVectorizer(
                n_features=384,
                alternate_sign=False,
                norm=None,
                ngram_range=(1, 2),
            )
            vectors = vectorizer.transform(texts).toarray().astype(np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-12)
        if vectors.ndim != 2 or vectors.shape[1] != 384:
            raise AssertionError(f"Expected embeddings with 384 columns; got {vectors.shape}")
        return vectors


def embedding_status() -> dict:
    """Return active embedding backend and last MiniLM loading issue, if any."""
    backend = "minilm" if _MODEL is not None else "hashing"
    return {
        "backend": backend,
        "model_name": MODEL_NAME if backend == "minilm" else None,
        "model_load_error": None if _MODEL_LOAD_ERROR is None else str(_MODEL_LOAD_ERROR),
    }
