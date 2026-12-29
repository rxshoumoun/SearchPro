"""Lightweight RAG over retrieved search pages and user uploaded PDFs.

Uses local Ollama embeddings (``nomic-embed-text``) and cosine similarity in
plain Python, so no vector database or new dependency is needed.  If embeddings
are not available, the caller gets the plain evidence text instead.

User uploaded PDFs (source tier ``user_document``) have priority: their best
chunks are always included, even when other sources score higher.
"""

import os
from time import perf_counter
from typing import Callable, Dict, List, Optional

from langchain_ollama import OllamaEmbeddings

from app_logging import log_event
from search_utils import USER_DOCUMENT_TIER


MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MAX_CHUNKS_PER_SOURCE = 5
MAX_CHUNKS_PER_UPLOAD = 24
MAX_CHUNKS = 160
TOP_K = 8
UPLOAD_TOP_K = 5
MAX_UPLOAD_SELECTED = 10
WEB_TOP_K_WITH_UPLOADS = 4
PLAIN_UPLOAD_CHUNKS = 4
DEFAULT_EMBED_MODEL = "nomic-embed-text"


def _chunk_text(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    chunks = []
    start = 0
    step = MAX_CHUNK_CHARS - CHUNK_OVERLAP
    while start < len(text):
        chunks.append(text[start:start + MAX_CHUNK_CHARS])
        if start + MAX_CHUNK_CHARS >= len(text):
            break
        start += step
    return chunks


def _sample_chunks(chunks: List[str], limit: int) -> List[str]:
    """Pick evenly spaced chunks so the start, middle, and end are covered."""
    if limit <= 0:
        return []
    if len(chunks) <= limit:
        return list(chunks)
    if limit == 1:
        return [chunks[0]]
    last_index = len(chunks) - 1
    indices = []
    for position in range(limit):
        index = round(position * last_index / (limit - 1))
        if not indices or index != indices[-1]:
            indices.append(index)
    return [chunks[index] for index in indices]


def _is_user_document(result: dict) -> bool:
    return str(result.get("source_tier") or "").strip() == USER_DOCUMENT_TIER


def _classify_embedding_error(error: Exception) -> str:
    """Return a short reason for an embedding failure."""
    status_code = getattr(error, "status_code", None)
    text = f"{type(error).__name__}: {error}".lower()
    if status_code == 404 or "not found" in text:
        return "model_missing"
    if any(
        token in text
        for token in (
            "connection",
            "connecterror",
            "refused",
            "unreachable",
            "timed out",
        )
    ):
        return "ollama_unreachable"
    return "embedding_error"


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _tier_line(result: dict) -> str:
    source_tier = str(result.get("source_tier") or "").strip()
    return f"Source tier: {source_tier}\n" if source_tier else ""


def _entry_text(
    index: int,
    result: dict,
    body_label: str,
    body: str,
) -> str:
    return (
        f"{index}. {result.get('title', 'Untitled')}\n"
        f"URL: {result.get('url', '')}\n"
        f"{_tier_line(result)}"
        f"{body_label}:{body}"
    )


def _plain_evidence(search_results: List[dict]) -> str:
    entries = []
    for index, result in enumerate(search_results, start=1):
        snippet = str(result.get("snippet", "")).strip()
        if _is_user_document(result):
            samples = _sample_chunks(
                _chunk_text(snippet), PLAIN_UPLOAD_CHUNKS
            )
            body = "\n\n[...]\n\n".join(samples) if samples else snippet
            entries.append(
                _entry_text(index, result, "Page content", f" {body}")
            )
        else:
            entries.append(
                _entry_text(index, result, "Page content", f" {snippet}")
            )
    return "\n\n".join(entries) or "No live search sources were available."


def _collect_chunks(search_results: List[dict]) -> List[tuple]:
    chunks = []
    upload_source_indexes = set()
    for source_index, result in enumerate(search_results):
        snippet = str(result.get("snippet", ""))
        if _is_user_document(result):
            upload_source_indexes.add(source_index)
            limit = MAX_CHUNKS_PER_UPLOAD
        else:
            limit = MAX_CHUNKS_PER_SOURCE
        source_chunks = _sample_chunks(_chunk_text(snippet), limit)
        for chunk in source_chunks:
            chunks.append((source_index, chunk))
            if len(chunks) >= MAX_CHUNKS:
                break
        if len(chunks) >= MAX_CHUNKS:
            break
    return chunks, upload_source_indexes


def retrieve_evidence(
    topic: str,
    search_results: List[dict],
    base_url: Optional[str] = None,
    on_warning: Optional[Callable[[dict], None]] = None,
) -> str:
    """Return evidence text with the most relevant chunks per source.

    Source numbers stay the same as the search result order, so citations
    like [1] still match the Sources section of the report. Chunks from user
    uploaded PDFs are always kept, and other chunks fill the remaining slots.

    If embeddings cannot be used, the caller gets plain evidence text. The
    reason and a pull hint go to the log and to ``on_warning`` when supplied.
    """
    if not search_results:
        return "No live search sources were available."

    chunks, upload_source_indexes = _collect_chunks(search_results)

    if not chunks:
        return _plain_evidence(search_results)

    started_at = perf_counter()
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    try:
        embedder = OllamaEmbeddings(
            model=embed_model,
            base_url=base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        chunk_vectors = embedder.embed_documents([chunk for _, chunk in chunks])
        topic_vector = embedder.embed_query(topic)
    except Exception as error:
        reason = _classify_embedding_error(error)
        pull_command = f"ollama pull {embed_model}"
        if reason == "model_missing":
            message = (
                f"RAG embeddings are off: the Ollama embedding model "
                f"'{embed_model}' is not installed. Research uses plain evidence "
                f"instead of ranked chunks. Run `{pull_command}` to enable RAG."
            )
        elif reason == "ollama_unreachable":
            message = (
                "RAG embeddings are off: the Ollama server cannot be reached. "
                "Research uses plain evidence instead of ranked chunks. Start "
                f"Ollama, then run `{pull_command}` to enable RAG."
            )
        else:
            message = (
                f"RAG embeddings failed ({type(error).__name__}). Research uses "
                "plain evidence instead of ranked chunks. Check the embedding "
                f"model with `{pull_command}`."
            )
        log_event(
            "rag_embedding_unavailable",
            level=30,
            reason=reason,
            model=embed_model,
            fallback="plain_evidence",
            error_type=type(error).__name__,
            hint=pull_command,
            duration_ms=(perf_counter() - started_at) * 1000,
        )
        if on_warning:
            on_warning(
                {
                    "code": "rag_embeddings_unavailable",
                    "reason": reason,
                    "message": message,
                }
            )
        return _plain_evidence(search_results)

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: _cosine(topic_vector, chunk_vectors[i]),
        reverse=True,
    )
    selected = []
    selected_set = set()

    if upload_source_indexes:
        for source_index in sorted(upload_source_indexes):
            picked = 0
            for i in ranked:
                if chunks[i][0] != source_index:
                    continue
                if len(selected) >= MAX_UPLOAD_SELECTED:
                    break
                if i in selected_set:
                    continue
                selected.append(i)
                selected_set.add(i)
                picked += 1
                if picked >= UPLOAD_TOP_K:
                    break
        fill_target = len(selected) + WEB_TOP_K_WITH_UPLOADS
        for i in ranked:
            if len(selected) >= fill_target:
                break
            if i not in selected_set and chunks[i][0] not in upload_source_indexes:
                selected.append(i)
                selected_set.add(i)
    else:
        for i in ranked[:TOP_K]:
            selected.append(i)
            selected_set.add(i)

    selected_by_source: Dict[int, List[str]] = {}
    for i in sorted(selected):
        source_index, chunk = chunks[i]
        selected_by_source.setdefault(source_index, []).append(chunk)

    entries = []
    for source_index in sorted(selected_by_source):
        result = search_results[source_index]
        excerpts = "\n\n[...]\n\n".join(selected_by_source[source_index])
        entries.append(
            _entry_text(
                source_index + 1,
                result,
                "Relevant excerpts",
                f"\n{excerpts}",
            )
        )
    upload_chunks_selected = sum(
        1 for i in selected if chunks[i][0] in upload_source_indexes
    )
    log_event(
        "rag_evidence_selected",
        source_count=len(search_results),
        selected_sources=len(selected_by_source),
        chunks=len(chunks),
        upload_source_count=len(upload_source_indexes),
        upload_chunks_selected=upload_chunks_selected,
        duration_ms=(perf_counter() - started_at) * 1000,
    )
    return "\n\n".join(entries)
