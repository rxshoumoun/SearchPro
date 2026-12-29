import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests
import trafilatura
from langchain_core.tools import tool
from app_logging import log_event, logger

MAX_RESULTS = 5
MAX_SNIPPET_CHARS = 2000
PAGE_FETCH_WORKERS = MAX_RESULTS

ACADEMIC_ENGINES = ["arxiv", "google scholar", "semantic scholar", "crossref"]
GENERAL_ENGINES = ["duckduckgo", "brave", "wikipedia"]
ACADEMIC_CATEGORIES = ["science"]
PRIMARY_ACADEMIC_TIER = "primary_academic"
SECONDARY_WEB_TIER = "secondary_web"
USER_DOCUMENT_TIER = "user_document"
DEFAULT_MIN_ACADEMIC_RESULTS = 3
MAX_TIERED_RESULTS = 8
SEARXNG_TIMEOUT_SECONDS = 10

AUTHORITATIVE_ACADEMIC_DOMAINS = (
    "ieeexplore.ieee.org",
    "arxiv.org",
    "scholar.google.com",
    "semanticscholar.org",
    "dl.acm.org",
    "springer.com",
    "sciencedirect.com",
    "nature.com",
    "ncbi.nlm.nih.gov",
)

LOW_VALUE_DOMAINS = (
    "pinterest.com",
    "quora.com",
    "reddit.com",
)

GENERAL_INFO_DOMAINS = (
    "wikipedia.org",
    "wikiwand.com",
    "britannica.com",
    "encyclopedia.com",
)

CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
SOURCES_SECTION_PATTERN = re.compile(
    r"\n{0,2}#{1,6}\s+Sources\s*(?:\n.*)?\Z",
    re.IGNORECASE | re.DOTALL,
)


def _normalize_url(url: str) -> str:
    """Normalize a URL so duplicate search results are merged."""
    url = url.strip()
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def dedupe_results(results: List[dict]) -> List[dict]:
    """Keep the first result per unique URL, in the original order."""
    seen = set()
    unique_results = []
    for result in results:
        url = str(result.get("url", "")).strip()
        if not url:
            continue
        key = _normalize_url(url)
        if key in seen:
            continue
        seen.add(key)
        unique_results.append(result)
    return unique_results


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

    candidates = dedupe_results(results)[:MAX_RESULTS]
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

    formatted_results = dedupe_results(formatted_results)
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


def _hostname(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _matches_domain(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith(f".{domain}")


def is_academic_url(url: str) -> bool:
    hostname = _hostname(url)
    return any(
        _matches_domain(hostname, domain)
        for domain in AUTHORITATIVE_ACADEMIC_DOMAINS
    )


def is_low_value_url(url: str) -> bool:
    hostname = _hostname(url)
    return any(_matches_domain(hostname, domain) for domain in LOW_VALUE_DOMAINS)


def is_general_info_url(url: str) -> bool:
    """Return True for general reference sites like Wikipedia."""
    hostname = _hostname(url)
    return any(
        _matches_domain(hostname, domain) for domain in GENERAL_INFO_DOMAINS
    )


def build_upload_source(upload: dict) -> dict:
    """Convert a stored user PDF upload into a top-priority evidence source."""
    upload_id = upload.get("id")
    filename = str(upload.get("filename") or "Uploaded PDF").strip()
    return {
        "title": filename,
        "url": f"/api/uploads/{upload_id}/file",
        "snippet": str(upload.get("text") or "").strip(),
        "engine": "user_upload",
        "source_tier": USER_DOCUMENT_TIER,
    }


def source_rank(result: dict) -> Tuple[int, int]:
    """Rank sources: user PDFs, academic papers, related web, general sites."""
    tier = str(result.get("source_tier") or "")
    url = str(result.get("url") or "")
    if tier == USER_DOCUMENT_TIER:
        tier_rank = 0
    elif tier == PRIMARY_ACADEMIC_TIER:
        tier_rank = 1
    elif is_general_info_url(url):
        tier_rank = 3
    else:
        tier_rank = 2
    return (tier_rank, 0 if is_academic_url(url) else 1)


def _query_searxng(
    query: str,
    engines: List[str],
    categories: Optional[List[str]] = None,
    timeout: int = SEARXNG_TIMEOUT_SECONDS,
) -> List[dict]:
    """Query the SearXNG JSON API and return raw results. Errors return []."""
    searxng_url = os.getenv("SEARXNG_URL", "http://localhost:8080").rstrip("/")
    params = {"q": query, "format": "json", "engines": ",".join(engines)}
    if categories:
        params["categories"] = ",".join(categories)
    try:
        response = requests.get(
            f"{searxng_url}/search",
            params=params,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as error:
        logger.warning(
            "tiered_search_request_failed engines=%s error_type=%s",
            ",".join(engines),
            type(error).__name__,
        )
        return []
    if not isinstance(payload, dict):
        return []
    raw_results = payload.get("results", [])
    return raw_results if isinstance(raw_results, list) else []


def _normalize_tier_result(result: object, tier: str) -> Optional[dict]:
    if not isinstance(result, dict):
        return None
    title = str(result.get("title") or "").strip()
    url = str(result.get("url") or "").strip()
    if not title or not url:
        return None
    return {
        "title": title,
        "url": url,
        "snippet": str(result.get("content") or "").strip(),
        "engine": str(result.get("engine") or "").strip(),
        "source_tier": tier,
    }


def _collect_tier(raw_results: List[dict], tier: str) -> List[dict]:
    normalized = []
    for raw_result in raw_results:
        result = _normalize_tier_result(raw_result, tier)
        if result:
            normalized.append(result)
    return dedupe_results(normalized)


def _academic_targeted_query(topic: str) -> str:
    return (
        f"{topic} (site:ieeexplore.ieee.org OR site:dl.acm.org "
        "OR site:link.springer.com)"
    )


def _search_primary_academic(
    topic: str, min_academic_results: int
) -> List[dict]:
    """Tier 1: academic engines, then a targeted IEEE/ACM/Springer query."""
    results = _collect_tier(
        _query_searxng(topic, ACADEMIC_ENGINES, ACADEMIC_CATEGORIES),
        PRIMARY_ACADEMIC_TIER,
    )
    if len(results) < min_academic_results:
        targeted = _collect_tier(
            _query_searxng(
                _academic_targeted_query(topic),
                ACADEMIC_ENGINES,
                ACADEMIC_CATEGORIES,
            ),
            PRIMARY_ACADEMIC_TIER,
        )
        results = dedupe_results(results + targeted)
    return results


def tiered_research_search(
    topic: str,
    min_academic_results: int = DEFAULT_MIN_ACADEMIC_RESULTS,
) -> List[dict]:
    """Run the tiered search: academic sources first, general web fallback.

    Tier 1 queries SearXNG with the science category and academic engines.
    Tier 2 runs only when Tier 1 returns fewer than min_academic_results
    results or Tier 1 fails. Errors never raise; the function returns the
    best available results or an empty list.
    """
    started_at = perf_counter()
    topic = (topic or "").strip()
    if not topic:
        return []
    try:
        min_results = max(1, int(min_academic_results))
    except (TypeError, ValueError):
        min_results = DEFAULT_MIN_ACADEMIC_RESULTS

    try:
        primary_results = _search_primary_academic(topic, min_results)
    except Exception as error:
        logger.warning(
            "tiered_search_primary_failed error_type=%s",
            type(error).__name__,
        )
        primary_results = []

    secondary_results = []
    if len(primary_results) < min_results:
        try:
            fallback_results = _collect_tier(
                _query_searxng(topic, GENERAL_ENGINES),
                SECONDARY_WEB_TIER,
            )
            secondary_results = [
                result
                for result in fallback_results
                if not is_low_value_url(result["url"])
            ]
        except Exception as error:
            logger.warning(
                "tiered_search_secondary_failed error_type=%s",
                type(error).__name__,
            )
            secondary_results = []

    combined_results = dedupe_results(primary_results + secondary_results)
    ranked_results = sorted(combined_results, key=source_rank)
    final_results = ranked_results[:MAX_TIERED_RESULTS]
    log_event(
        "tiered_search_completed",
        duration_ms=(perf_counter() - started_at) * 1000,
        primary_count=len(primary_results),
        secondary_count=len(secondary_results),
        result_count=len(final_results),
    )
    return final_results


@tool
def academic_research_search(
    query: str,
    min_academic_results: int = DEFAULT_MIN_ACADEMIC_RESULTS,
) -> str:
    """Search for academic and peer-reviewed sources first, then fall back to the general web.

    Use this tool to find sources for a research topic. It automatically
    prioritizes peer-reviewed papers and conference papers from the local
    SearXNG instance: arXiv, Google Scholar, Semantic Scholar, and CrossRef,
    including IEEE Xplore, ACM Digital Library, and Springer papers found
    through them. These results are tagged primary_academic. When fewer than
    min_academic_results valid academic results are found, or when the academic
    search fails, the tool falls back to a general web search with DuckDuckGo,
    Brave, and Wikipedia and drops low-value sites such as Pinterest, Quora,
    and Reddit. Fallback results are tagged secondary_web. Results are
    deduplicated by URL, and authoritative academic domains are ranked first.
    The tool returns a JSON list of dicts with title, url, snippet, engine, and
    source_tier. Cite only URLs returned by this tool.
    """
    results = tiered_research_search(
        query,
        min_academic_results=min_academic_results,
    )
    return json.dumps(results, ensure_ascii=False)


def remove_sources_section(report: str) -> str:
    return SOURCES_SECTION_PATTERN.sub("", report.strip()).strip()


def build_sources(search_results: List[dict]) -> List[dict]:
    """Build the canonical numbered source list from search results."""
    sources = []
    seen = set()
    for result in search_results:
        url = str(result.get("url", "")).strip()
        if not url:
            continue
        key = _normalize_url(url)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "id": len(sources) + 1,
                "title": str(result.get("title", "")).strip(),
                "url": url,
                "source_tier": str(result.get("source_tier") or "").strip(),
            }
        )
    return sources


def _citation_ids(report: str) -> List[int]:
    ordered_ids = []
    for match in CITATION_PATTERN.finditer(report):
        for raw_number in match.group(1).split(","):
            number = int(raw_number.strip())
            if number not in ordered_ids:
                ordered_ids.append(number)
    return ordered_ids


def refine_citations(report: str, search_results: List[dict]) -> Tuple[str, List[dict]]:
    """Make every citation in the report point to a real source.

    - Unknown citation numbers (for example [9] with 5 sources) are removed.
    - If the report cites sources, only cited sources are listed, renumbered
      so [1], [2], ... match the Sources section. Cited user uploaded PDFs
      (user_document) come first, then the other sources in order of first
      citation.
    - If the report has no valid citations, all sources are listed so the
      evidence stays traceable.
    Returns the final Markdown report and citation metadata for the UI.
    """
    sources = build_sources(search_results)
    base_report = remove_sources_section(report)

    if not sources:
        cleaned_report = CITATION_PATTERN.sub("", base_report).strip()
        return cleaned_report, []

    source_by_id = {source["id"]: source for source in sources}
    cited_ids = [
        number for number in _citation_ids(base_report) if number in source_by_id
    ]

    if cited_ids:
        upload_ids = [
            old_id
            for old_id in cited_ids
            if source_by_id[old_id].get("source_tier") == USER_DOCUMENT_TIER
        ]
        other_ids = [old_id for old_id in cited_ids if old_id not in upload_ids]
        ordered_ids = upload_ids + other_ids
        mapping = {old_id: new_id for new_id, old_id in enumerate(ordered_ids, 1)}

        def rewrite(match: re.Match) -> str:
            numbers = [int(part.strip()) for part in match.group(1).split(",")]
            mapped = []
            for number in numbers:
                new_number = mapping.get(number)
                if new_number is not None and new_number not in mapped:
                    mapped.append(new_number)
            if not mapped:
                return ""
            return "[" + ", ".join(str(number) for number in mapped) + "]"

        refined_report = CITATION_PATTERN.sub(rewrite, base_report)
        refined_report = re.sub(r"[ \t]+([.,;:!?])", r"\1", refined_report)
        listed_sources = [source_by_id[old_id] for old_id in ordered_ids]
        cited_count = len(listed_sources)
    else:
        cleaned_report = CITATION_PATTERN.sub("", base_report)
        refined_report = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned_report).strip()
        listed_sources = sources
        cited_count = 0

    final_sources = [
        {
            "id": new_id,
            "title": source["title"],
            "url": source["url"],
            "source_tier": source.get("source_tier", ""),
            "cited": new_id <= cited_count if cited_ids else False,
        }
        for new_id, source in enumerate(listed_sources, 1)
    ]
    source_lines = [
        f"[{source['id']}] {source['title']} - {source['url']}"
        if source["title"]
        else f"[{source['id']}] {source['url']}"
        for source in final_sources
    ]
    final_report = f"{refined_report}\n\n## Sources\n\n" + "\n".join(source_lines)
    log_event(
        "citations_refined",
        available=len(sources),
        cited=cited_count,
        listed=len(final_sources),
        invalid_removed=len(
            [
                number
                for number in _citation_ids(base_report)
                if number not in source_by_id
            ]
        ),
    )
    return final_report, final_sources


def append_sources_section(report: str, search_results: List[Dict[str, str]]) -> str:
    """Return the report with valid citations and a matching Sources section."""
    refined_report, _ = refine_citations(report, search_results)
    return refined_report
