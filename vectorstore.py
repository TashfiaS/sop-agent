"""
Vector store — ChromaDB wrapper.

Features:
  - Persistent local storage (survives restarts).
  - Named collections so multiple writing styles can coexist.
  - Upsert semantics (re-indexing a file replaces old chunks).
  - Top-k similarity retrieval.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from embed import embed_texts, embed_single
from ingest import DocumentChunk

logger = logging.getLogger(__name__)

# Default persist directory — relative to this file's location
_DEFAULT_DB_DIR = str(Path(__file__).parent / "chroma_db")
_DEFAULT_COLLECTION = "sop_chunks"


# ── ChromaDB client factory ───────────────────────────────────────────────────

def _get_client(persist_dir: str):
    try:
        import chromadb
    except ImportError:
        raise ImportError(
            "chromadb is not installed. Run: pip install chromadb"
        )
    # chromadb >= 0.4 API
    client = chromadb.PersistentClient(path=persist_dir)
    return client


# ── VectorStore class ─────────────────────────────────────────────────────────

class VectorStore:
    """
    Thin wrapper around a single ChromaDB collection.

    Parameters
    ----------
    collection_name : str
        Logical name — use different names for different writing styles.
    persist_dir : str
        Directory where ChromaDB stores its data on disk.
    """

    def __init__(
        self,
        collection_name: str = _DEFAULT_COLLECTION,
        persist_dir: str = _DEFAULT_DB_DIR,
    ):
        os.makedirs(persist_dir, exist_ok=True)
        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._client = _get_client(persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready — collection '%s', dir='%s', count=%d",
            collection_name,
            persist_dir,
            self._collection.count(),
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def count(self) -> int:
        return self._collection.count()

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[DocumentChunk], batch_size: int = 128) -> int:
        """
        Embed and upsert *chunks* into the collection.

        Uses upsert so that re-indexing the same file replaces old data.
        Returns the number of chunks added/updated.
        """
        if not chunks:
            return 0

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            ids = [c.source for c in batch]
            metadatas = [c.metadata for c in batch]

            logger.info(
                "Embedding batch %d–%d …",
                start,
                start + len(batch) - 1,
            )
            embeddings = embed_texts(texts, show_progress=True)

            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            total += len(batch)

        logger.info("Upserted %d chunks. Collection size: %d", total, self.count)
        return total

    # ── Deletion ──────────────────────────────────────────────────────────────

    def delete_by_filename(self, filename: str) -> None:
        """Remove all chunks that came from a specific file."""
        results = self._collection.get(where={"filename": filename})
        ids = results.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
            logger.info("Deleted %d chunks from '%s'.", len(ids), filename)

    def clear(self) -> None:
        """Drop and recreate the collection (wipe all data)."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection '%s' cleared.", self._collection_name)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Find the *top_k* most relevant chunks for *query*.

        Returns a list of dicts:
          {text, source, distance, metadata}
        sorted by ascending distance (most similar first).
        """
        if self.count == 0:
            return []

        query_embedding = embed_single(query)
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self.count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        return [
            {
                "text": doc,
                "source": meta.get("filename", "unknown"),
                "distance": dist,
                "metadata": meta,
            }
            for doc, meta, dist in zip(docs, metas, dists)
        ]

    # ── Listing ───────────────────────────────────────────────────────────────

    def list_sources(self) -> List[str]:
        """Return unique filenames currently indexed."""
        if self.count == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        filenames: set[str] = set()
        for meta in results.get("metadatas", []):
            if meta and "filename" in meta:
                filenames.add(meta["filename"])
        return sorted(filenames)


# ── Collection management helpers ─────────────────────────────────────────────

def list_collections(persist_dir: str = _DEFAULT_DB_DIR) -> List[str]:
    """Return names of all collections in the store."""
    if not Path(persist_dir).exists():
        return []
    client = _get_client(persist_dir)
    return [c.name for c in client.list_collections()]


def get_or_create_store(
    style_name: str = "default",
    persist_dir: str = _DEFAULT_DB_DIR,
) -> VectorStore:
    """Factory — returns a VectorStore for a named writing-style collection."""
    collection_name = f"sop_{style_name.lower().replace(' ', '_')}"
    return VectorStore(collection_name=collection_name, persist_dir=persist_dir)
