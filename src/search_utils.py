import os
import re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import requests
import trafilatura
from app_logging import logger

MAX_RESULTS = 5
MAX_SNIPPET_CHARS = 2000
PAGE_FETCH_WORKERS = MAX_RESULTS


def _extract_page(result: Dict[str, str]) -> Tuple[Optional[Dict[str, str]], bool, bool]:
    """Fetch and extract one search result page. Safe to run in a worker thread."""
    title = result.get("title", "").strip()
    url = result.get("url", "").strip()
    snippet = result.get("content", "").strip()
    if not title or not url:
        return None, False, False

    extracted = False
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            page_text = trafilatura.extract(
                downloaded,
                output_format="markdown",
            )
            if page_text:
                snippet = page_text.strip()
                extracted = True
    except Exception:
        # Keep the search snippet when a page cannot be fetched or parsed.
        pass

    if snippet:
        snippet = snippet[:MAX_SNIPPET_CHARS]
        return {"title": title, "url": url, "snippet": snippet}, True, extracted
    return None, True, extracted


def search_searxng(topic: str) -> List[Dict[str, str]]:
    search_started_at = perf_counter()
    searxng_url = os.getenv("SEARXNG_URL", "http://localhost:8080").rstrip("/")
    request_started_at = perf_counter()
    try:
        response = requests.get(
            f"{searxng_url}/search",
            params={"q": topic, "format": "json"},
            timeout=10,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
    except Exception as error:
        logger.warning(
            "search_api_failed duration_ms=%.2f error_type=%s",
            (perf_counter() - request_started_at) * 1000,
            type(error).__name__,
        )
        raise

    candidates = results[:MAX_RESULTS]
    logger.info(
        "search_api_completed duration_ms=%.2f candidate_count=%d",
        (perf_counter() - request_started_at) * 1000,
        len(candidates),
    )

    formatted_results = []
    pages_attempted = 0
    pages_extracted = 0
    extraction_started_at = perf_counter()
    try:
        if candidates:
            with ThreadPoolExecutor(max_workers=PAGE_FETCH_WORKERS) as executor:
                page_results = list(executor.map(_extract_page, candidates))
        else:
            page_results = []
        for page, attempted, extracted in page_results:
            if attempted:
                pages_attempted += 1
            if extracted:
                pages_extracted += 1
            if page:
                formatted_results.append(page)
    except Exception as error:
        logger.warning(
            "search_page_extraction_failed duration_ms=%.2f pages_attempted=%d "
            "error_type=%s",
            (perf_counter() - extraction_started_at) * 1000,
            pages_attempted,
            type(error).__name__,
        )
        raise

    logger.info(
        "search_page_extraction_completed duration_ms=%.2f pages_attempted=%d "
        "pages_extracted=%d result_count=%d",
        (perf_counter() - extraction_started_at) * 1000,
        pages_attempted,
        pages_extracted,
        len(formatted_results),
    )
    logger.info(
        "search_completed duration_ms=%.2f result_count=%d",
        (perf_counter() - search_started_at) * 1000,
        len(formatted_results),
    )

    return formatted_results


def append_sources_section(report: str, search_results: List[Dict[str, str]]) -> str:
    """Append a numbered Sources section and remove any duplicate trailing section."""
    base_report = re.sub(
        r"\n{0,2}#{1,6}\s+Sources\s*\n.*\Z",
        "",
        report.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()

    seen_urls = set()
    sources = []
    for result in search_results:
        url = str(result.get("url", "")).strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        title = str(result.get("title", "")).strip()
        sources.append((title, url))

    if not sources:
        return base_report

    source_lines = [
        f"[{index}] {title} - {url}" if title else f"[{index}] {url}"
        for index, (title, url) in enumerate(sources, start=1)
    ]
    return f"{base_report}\n\n## Sources\n\n" + "\n".join(source_lines)
