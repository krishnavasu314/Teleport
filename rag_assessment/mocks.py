"""Mocked Vertex AI style classes used by the local RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MockEmbedding:
    values: list[float]


@dataclass
class MockGenerationResponse:
    text: str


class TextEmbeddingModel:
    """Small stand-in for vertexai.language_models.TextEmbeddingModel."""

    def __init__(self, model_name: str, embedding_backend) -> None:
        self.model_name = model_name
        self.embedding_backend = embedding_backend

    @classmethod
    def from_pretrained(cls, model_name: str, embedding_backend):
        return cls(model_name=model_name, embedding_backend=embedding_backend)

    def get_embeddings(self, texts: list[str]) -> list[MockEmbedding]:
        vectors = self.embedding_backend.embed_texts(texts)
        return [MockEmbedding(values=row.tolist()) for row in vectors]


class GenerativeModel:
    """Rule-based query expander with a Vertex-like interface."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def generate_content(self, prompt: str) -> MockGenerationResponse:
        query = prompt.split("USER_QUERY:", maxsplit=1)[-1].strip()
        return MockGenerationResponse(text=self._expand_query(query))

    def _expand_query(self, query: str) -> str:
        lowered = query.lower()

        if "peak load" in lowered or "high traffic" in lowered or "burst" in lowered:
            return (
                f"{query} autoscaling burst traffic queue buffering cache "
                "load balancer backpressure rate limiting throughput"
            )

        if "deploy" in lowered or "release" in lowered or "version" in lowered:
            return (
                f"{query} canary deployment health checks feature flags "
                "rollback release safety"
            )

        if "fail" in lowered or "recovery" in lowered or "region" in lowered:
            return (
                f"{query} multi-region failover replication backups "
                "circuit breakers retry disaster recovery"
            )

        return f"{query} architecture operations reliability performance"
