"""
Embedding layer — wraps sentence-transformers for easy reuse.

Model: all-MiniLM-L6-v2
  - 384-dimensional embeddings
  - Very fast on CPU
  - Strong semantic similarity performance
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Union

logger = logging.getLogger(__name__)

_MODEL_NAME = "all-MiniLM-L6-v2"


# ── Singleton model loader ────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_model():
    """Load (and cache) the sentence-transformer model once per process."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Run: pip install sentence-transformers"
        )
    logger.info("Loading embedding model '%s' …", _MODEL_NAME)
    model = SentenceTransformer(_MODEL_NAME)
    logger.info("Embedding model loaded (dim=%d).", model.get_sentence_embedding_dimension())
    return model


def get_embedding_dimension() -> int:
    return _load_model().get_sentence_embedding_dimension()


# ── Public API ────────────────────────────────────────────────────────────────

def embed_texts(
    texts: List[str],
    batch_size: int = 64,
    show_progress: bool = False,
) -> List[List[float]]:
    """
    Embed a list of strings.

    Returns a list of float lists (one per input text).
    ChromaDB expects plain Python lists, not numpy arrays.
    """
    if not texts:
        return []

    model = _load_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,   # cosine similarity ≡ dot-product
    )
    return embeddings.tolist()


def embed_single(text: str) -> List[float]:
    """Embed a single string — convenience wrapper."""
    return embed_texts([text])[0]


def compute_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Cosine similarity between two pre-normalised vectors.
    Since we normalise in embed_texts, this is just the dot product.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same dimension.")
    return sum(a * b for a, b in zip(vec_a, vec_b))
