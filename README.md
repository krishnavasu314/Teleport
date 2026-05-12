# Semantic RAG and Vector Search Assessment

This repository contains a local semantic retrieval pipeline built for the assessment prompt. It compares two retrieval strategies and can also index real local files:

- Strategy A: raw vector search
- Strategy B: AI-enhanced retrieval through mocked query expansion

The project is intentionally small, readable, and interview-friendly while still using a stronger retrieval stack:

- `rag_assessment/embeddings.py`: local embedding adapter using `sentence-transformers`
- `rag_assessment/vector_store.py`: FAISS vector store using cosine-style similarity through normalized inner product
- `rag_assessment/mocks.py`: mocked `TextEmbeddingModel` and `GenerativeModel`
- `rag_assessment/retrieval.py`: ingestion, retrieval, and benchmark orchestration
- `rag_assessment/benchmark.py`: CLI entry point for the comparison output
- `tests/`: pytest coverage for mocks and retrieval behavior
- `retrieval_benchmark.md`: benchmark evidence for submission

## Requirements

- Python 3.13
- Internet access on first run so `sentence-transformers` can download the `all-MiniLM-L6-v2` model into the local cache
- Input data can be provided as `json`, `csv`, `txt`, or `md`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, you can run commands directly with:

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the benchmark

```powershell
.\.venv\Scripts\python -m rag_assessment.benchmark
```

This prints the structured JSON comparison for the three benchmark queries required by the assessment.

You can benchmark your own file too:

```powershell
.\.venv\Scripts\python -m rag_assessment.benchmark --data .\data\documents.json
```

## Run an ad hoc search

```powershell
.\.venv\Scripts\python -m rag_assessment.cli search "How does the system handle peak load?"
```

Expanded retrieval:

```powershell
.\.venv\Scripts\python -m rag_assessment.cli search "How does the system handle peak load?" --expanded
```

Search your own file:

```powershell
.\.venv\Scripts\python -m rag_assessment.cli search "What does this file say about scaling?" --data .\my_notes.txt --expanded
```

Note: the first run may download the `all-MiniLM-L6-v2` sentence-transformer model into the local cache.

## Run tests

```powershell
.\.venv\Scripts\python -m pytest
```

## What the code does

1. Loads documents from `data/documents.json` by default, or from a user-supplied `json`, `csv`, `txt`, or `md` file
2. Chunks raw text files into retrieval-sized segments
3. Generates sentence embeddings for each chunk
4. Stores those vectors in a FAISS index
5. Runs semantic search for the original query
6. Optionally runs semantic search again after mocked query expansion
7. Returns top-k retrieval results in JSON form

## Similarity metric choice

Cosine similarity is used instead of Euclidean distance because semantic embeddings are usually compared by direction rather than magnitude. In this project, document and query vectors are normalized first, then searched with a FAISS inner-product index. With normalized vectors, inner product behaves like cosine similarity, which is a strong default for semantic retrieval.

## Migration path to Vertex AI Vector Search

In production, the local embedding adapter would be replaced with Vertex AI text embeddings and the FAISS index would be replaced with Vertex AI Vector Search (Matching Engine):

1. Replace the mocked `TextEmbeddingModel` with the real Vertex AI SDK client.
2. Generate embeddings during ingestion and upsert them into a Matching Engine index.
3. Store document metadata in a serving layer or database keyed by vector id.
4. Keep the query expansion step behind a feature flag so raw and enhanced retrieval can be benchmarked side by side.
5. Add a real document ingestion pipeline for PDFs, docs, or database records before indexing.
