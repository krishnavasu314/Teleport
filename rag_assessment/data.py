"""Dataset loading utilities for the retrieval pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rag_assessment.chunking import chunk_text


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.json"


def load_documents(source_path: str | None = None) -> list[dict]:
    """Load documents from json, csv, txt, or md files."""
    path = Path(source_path) if source_path else DEFAULT_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(f"Document source not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json_documents(path)
    if suffix == ".csv":
        return _load_csv_documents(path)
    if suffix in {".txt", ".md", ".markdown"}:
        return _load_text_documents(path)

    raise ValueError(
        f"Unsupported file type: {suffix}. Use json, csv, txt, md, or markdown."
    )


def _load_json_documents(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(payload, dict) and "documents" in payload:
        payload = payload["documents"]

    if not isinstance(payload, list):
        raise ValueError("JSON input must be a list of documents or a documents object.")

    return _normalize_documents(payload)


def _load_csv_documents(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return _normalize_documents(list(reader))


def _load_text_documents(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    title = path.stem.replace("_", " ").replace("-", " ").title()

    return [
        {
            "id": f"{path.stem}_chunk_{index}",
            "title": title,
            "text": chunk,
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def _normalize_documents(raw_documents: list[dict]) -> list[dict]:
    documents: list[dict] = []

    for index, item in enumerate(raw_documents, start=1):
        title = str(item.get("title", f"Document {index}")).strip()
        text = str(item.get("text", "")).strip()
        document_id = str(item.get("id", f"chunk_{index}")).strip()

        if not text:
            continue

        documents.append({"id": document_id, "title": title, "text": text})

    if not documents:
        raise ValueError("No usable documents were loaded from the source file.")

    return documents

