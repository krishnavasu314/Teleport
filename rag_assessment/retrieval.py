"""Main orchestration class for ingestion, retrieval, and benchmarking."""

from __future__ import annotations

import json

import numpy as np

from rag_assessment.data import load_documents
from rag_assessment.embeddings import LocalEmbeddingModel
from rag_assessment.mocks import GenerativeModel, TextEmbeddingModel
from rag_assessment.vector_store import SimpleVectorStore


EMBEDDING_MODEL_NAME = "textembedding-gecko-mock"
QUERY_EXPANDER_MODEL_NAME = "gemini-query-expander-mock"


class ContextAwareRetrievalEngine:
    """Coordinates ingestion, retrieval, query expansion, and benchmarking."""

    def __init__(self, source_path: str | None = None) -> None:
        self.embedding_backend = LocalEmbeddingModel()
        self.embedding_model = TextEmbeddingModel.from_pretrained(
            model_name=EMBEDDING_MODEL_NAME,
            embedding_backend=self.embedding_backend,
        )
        self.generative_model = GenerativeModel(QUERY_EXPANDER_MODEL_NAME)
        self.vector_store = SimpleVectorStore()
        self.source_path = source_path
        self.documents = load_documents(source_path)

    def ingest_documents(self) -> None:
        """Embed all document chunks and load them into the vector store."""
        document_texts = [self._build_document_text(item) for item in self.documents]
        embeddings = self.embedding_model.get_embeddings(document_texts)
        vectors = np.array([item.values for item in embeddings], dtype="float32")
        self.vector_store.add(self.documents, vectors)

    def search_raw(self, query: str, top_k: int = 3) -> list[dict]:
        """Run direct vector similarity search with the original query."""
        query_vector = self.embedding_backend.embed_query(query)
        return self.vector_store.search(query_vector=query_vector, top_k=top_k)

    def expand_query(self, query: str) -> str:
        """Rewrite the query into a more retrieval-friendly form."""
        prompt = self._build_query_expansion_prompt(query)
        return self.generative_model.generate_content(prompt).text

    def search_with_expansion(self, query: str, top_k: int = 3) -> dict:
        """Expand the query first, then run vector search."""
        expanded_query = self.expand_query(query)
        query_vector = self.embedding_backend.embed_query(expanded_query)
        results = self.vector_store.search(query_vector=query_vector, top_k=top_k)
        return {"expanded_query": expanded_query, "results": results}

    def benchmark_queries(self, queries: list[str], top_k: int = 3) -> list[dict]:
        """Compare raw search and expanded-query search for several queries."""
        comparison_rows = []
        for query in queries:
            comparison_rows.append(
                {
                    "query": query,
                    "strategy_a_raw_vector_search": self.search_raw(query, top_k=top_k),
                    "strategy_b_ai_enhanced_retrieval": self.search_with_expansion(
                        query, top_k=top_k
                    ),
                }
            )
        return comparison_rows

    def benchmark_as_json(self, queries: list[str], top_k: int = 3) -> str:
        data = self.benchmark_queries(queries=queries, top_k=top_k)
        return json.dumps(data, indent=2)

    @staticmethod
    def _build_document_text(item: dict) -> str:
        return f"{item['title']}. {item['text']}"

    @staticmethod
    def _build_query_expansion_prompt(query: str) -> str:
        return (
            "Rewrite the user query for semantic retrieval. Add domain terms, but "
            "keep the original intent.\n"
            f"USER_QUERY: {query}"
        )
