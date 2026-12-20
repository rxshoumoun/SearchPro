"""Lightweight RAG over retrieved search pages.

Uses local Ollama embeddings (``nomic-embed-text``) and cosine similarity in
plain Python, so no vector database or new dependency is needed.  If embeddings
are not available, the caller gets the plain evidence text instead.
"""

import os
from typing import Dict, List, Optional

from langchain_ollama import OllamaEmbeddings


MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MAX_CHUNKS = 24
TOP_K = 6


def _chunk_text(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    chunks = []
    start = 0
    step = MAX_CHUNK_CHARS - CHUNK_OVERLAP
    while start < len(text) and len(chunks) < MAX_CHUNKS:
        chunks.append(text[start:start + MAX_CHUNK_CHARS])
        start += step
    return chunks


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _plain_evidence(search_results: List[dict]) -> str:
    return "\n\n".join(
        f"{index}. {result.get('title', 'Untitled')}\n"
        f"URL: {result.get('url', '')}\n"
        f"Page content: {result.get('snippet', '')}"
        for index, result in enumerate(search_results, start=1)
    ) or "No live search sources were available."


def retrieve_evidence(
    topic: str,
    search_results: List[dict],
    base_url: Optional[str] = None,
) -> str:
    """Return evidence text with the most relevant chunks per source.

    Source numbers stay the same as the search result order, so citations
    like [1] still match the Sources section of the report.
    """
    if not search_results:
        return "No live search sources were available."

    chunks = []
    for source_index, result in enumerate(search_results):
        for chunk in _chunk_text(str(result.get("snippet", ""))):
            chunks.append((source_index, chunk))
            if len(chunks) >= MAX_CHUNKS:
                break
        if len(chunks) >= MAX_CHUNKS:
            break

    if not chunks:
        return _plain_evidence(search_results)

    try:
        embedder = OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            base_url=base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        chunk_vectors = embedder.embed_documents([chunk for _, chunk in chunks])
        topic_vector = embedder.embed_query(topic)
    except Exception:
        return _plain_evidence(search_results)

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: _cosine(topic_vector, chunk_vectors[i]),
        reverse=True,
    )[:TOP_K]

    selected_by_source: Dict[int, List[str]] = {}
    for i in sorted(ranked, key=lambda idx: chunks[idx][0]):
        source_index, chunk = chunks[i]
        selected_by_source.setdefault(source_index, []).append(chunk)

    entries = []
    for source_index in sorted(selected_by_source):
        result = search_results[source_index]
        excerpts = "\n\n[...]\n\n".join(selected_by_source[source_index])
        entries.append(
            f"{source_index + 1}. {result.get('title', 'Untitled')}\n"
            f"URL: {result.get('url', '')}\n"
            f"Relevant excerpts:\n{excerpts}"
        )
    return "\n\n".join(entries)
