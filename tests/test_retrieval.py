from rag_assessment.retrieval import ContextAwareRetrievalEngine


def build_engine() -> ContextAwareRetrievalEngine:
    engine = ContextAwareRetrievalEngine()
    engine.ingest_documents()
    return engine


def test_ingestion_populates_vector_store():
    engine = build_engine()

    assert engine.vector_store.index is not None
    assert engine.vector_store.vector_count == 8
    assert len(engine.documents) == 8


def test_query_expansion_adds_peak_load_terms():
    engine = build_engine()

    expanded_query = engine.expand_query("How does the system handle peak load?")

    assert "autoscaling" in expanded_query
    assert "backpressure" in expanded_query


def test_ai_enhanced_retrieval_prioritizes_peak_load_chunk():
    engine = build_engine()

    result = engine.search_with_expansion("How does the system handle peak load?", top_k=3)

    assert result["results"][0]["id"] == "chunk_2"


def test_raw_search_returns_requested_top_k():
    engine = build_engine()

    results = engine.search_raw("How does the system handle peak load?", top_k=3)

    assert len(results) == 3


def test_engine_can_load_documents_from_text_file(tmp_path):
    source_file = tmp_path / "notes.txt"
    source_file.write_text(
        "Caching keeps repeated reads fast. "
        "Autoscaling adds replicas when traffic spikes. "
        "Queues absorb short bursts of incoming work.",
        encoding="utf-8",
    )

    engine = ContextAwareRetrievalEngine(source_path=str(source_file))
    engine.ingest_documents()
    results = engine.search_raw("How does the system handle burst traffic?", top_k=1)

    assert engine.vector_store.vector_count >= 1
    assert results[0]["id"].startswith("notes_chunk_")
