"""Small FAISS-backed vector store for semantic search."""

from __future__ import annotations

import faiss
import numpy as np


class SimpleVectorStore:
    """Stores document vectors in a flat FAISS index."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.titles: list[str] = []
        self.index: faiss.IndexFlatIP | None = None
        self.vector_count = 0

    def add(self, items: list[dict], vectors: np.ndarray) -> None:
        """Replace the in-memory index with the supplied document vectors."""
        self.ids = [item["id"] for item in items]
        self.titles = [item["title"] for item in items]
        self.texts = [item["text"] for item in items]
        normalized_vectors = vectors.astype("float32")
        self.index = faiss.IndexFlatIP(normalized_vectors.shape[1])
        self.index.add(normalized_vectors)
        self.vector_count = int(self.index.ntotal)

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[dict]:
        """Return the top-k most similar documents for one query vector."""
        if self.index is None:
            raise ValueError("Vector store is empty. Run ingestion first.")

        query_batch = np.array([query_vector], dtype="float32")
        scores, indexes = self.index.search(query_batch, top_k)

        results = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0:
                continue
            results.append(
                {
                    "id": self.ids[index],
                    "title": self.titles[index],
                    "text": self.texts[index],
                    "score": round(float(score), 4),
                }
            )
        return results
