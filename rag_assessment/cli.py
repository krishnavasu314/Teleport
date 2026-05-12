"""CLI for running benchmarks and ad hoc semantic search."""

from __future__ import annotations

import argparse
import json

from rag_assessment.benchmark import BENCHMARK_QUERIES
from rag_assessment.retrieval import ContextAwareRetrievalEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local semantic retrieval CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark_parser = subparsers.add_parser("benchmark", help="Run benchmark queries")
    benchmark_parser.add_argument("--data", help="Path to json, csv, txt, or md source")
    benchmark_parser.add_argument("--top-k", type=int, default=3, help="Top results to return")

    search_parser = subparsers.add_parser("search", help="Run one semantic search")
    search_parser.add_argument("query", help="User query to search")
    search_parser.add_argument("--data", help="Path to json, csv, txt, or md source")
    search_parser.add_argument("--top-k", type=int, default=3, help="Top results to return")
    search_parser.add_argument(
        "--expanded",
        action="store_true",
        help="Use query expansion before retrieval",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    engine = ContextAwareRetrievalEngine(source_path=args.data)
    engine.ingest_documents()

    if args.command == "benchmark":
        print(engine.benchmark_as_json(BENCHMARK_QUERIES, top_k=args.top_k))
        return

    if args.expanded:
        result = engine.search_with_expansion(args.query, top_k=args.top_k)
    else:
        result = engine.search_raw(args.query, top_k=args.top_k)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

