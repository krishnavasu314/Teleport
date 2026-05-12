"""Command-line benchmark runner for the local RAG assessment."""

from __future__ import annotations

import argparse

from rag_assessment.retrieval import ContextAwareRetrievalEngine


BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What makes deployments safe when a new version is released?",
    "How does the platform recover from a regional failure?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the benchmark comparison")
    parser.add_argument("--data", help="Path to json, csv, txt, or md source")
    parser.add_argument("--top-k", type=int, default=3, help="Top results to return")
    args = parser.parse_args()

    engine = ContextAwareRetrievalEngine(source_path=args.data)
    engine.ingest_documents()
    print(engine.benchmark_as_json(BENCHMARK_QUERIES, top_k=args.top_k))


if __name__ == "__main__":
    main()
