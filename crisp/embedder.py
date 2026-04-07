"""
embedder.py — Sentence embedding utilities using sentence-transformers.

Model: all-MiniLM-L6-v2
Caches the model instance to avoid repeated loading.
"""

from sentence_transformers import SentenceTransformer
import numpy as np

_model_cache: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model() -> SentenceTransformer:
    """Load and cache the embedding model (singleton)."""
    global _model_cache
    if _model_cache is None:
        print(f"[CRISP:embedder] Loading model '{MODEL_NAME}'...")
        _model_cache = SentenceTransformer(MODEL_NAME)
        print(f"[CRISP:embedder] Model loaded.")
    return _model_cache


def embed(text: str) -> list[float]:
    """
    Embed a single string and return a flat list of floats.

    Args:
        text: The text to embed.

    Returns:
        A list of floats representing the embedding vector.
    """
    model = _get_model()
    vector: np.ndarray = model.encode(text, convert_to_numpy=True)
    return vector.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of strings in one batch pass.

    Args:
        texts: List of strings to embed.

    Returns:
        List of embedding vectors (each a list of floats).
    """
    model = _get_model()
    vectors: np.ndarray = model.encode(texts, convert_to_numpy=True)
    return vectors.tolist()
