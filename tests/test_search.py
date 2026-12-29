import json
import os
import sys
from threading import Event
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app_logging import invoke_with_timing
from agents import (
    APITokenLimitError,
    create_analyst_agent,
    create_llm,
    create_research_agent,
    create_writer_agent,
    generate_research_plan,
    run_research_team,
)
from rag import retrieve_evidence
from search_utils import (
    academic_research_search,
    append_sources_section,
    build_upload_source,
    dedupe_results,
    refine_citations,
    search_searxng,
    source_rank,
    tiered_research_search,
)


class SearXNGSearchTests(unittest.TestCase):
    @patch("agents.ChatOllama")
    def test_create_llm_configures_qwen_ollama_endpoint(self, ollama):
        create_llm(provider="ollama", model="qwen3.5:4b", base_url="http://ollama:11434")

        ollama.assert_called_once_with(
            model="qwen3.5:4b",
            temperature=0.1,
            top_p=0.8,
            top_k=20,
            repeat_penalty=1.1,
            num_predict=512,
            reasoning=False,
            keep_alive="30m",
            base_url="http://ollama:11434",
        )

    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"})
    @patch("agents.ChatGoogleGenerativeAI")
    def test_create_llm_preserves_google_provider(self, google):
        create_llm(provider="google", model="gemini-test")

        google.assert_called_once_with(
            model="gemini-test",
            temperature=0.1,
            api_key="test-key",
        )

    @patch.dict(os.environ, {"GOOGLE_API_KEY": ""})
    @patch("agents.ChatGoogleGenerativeAI")
    def test_create_llm_uses_request_api_key_over_environment(self, google):
        create_llm(provider="google", model="gemini-test", api_key="request-key")

        google.assert_called_once_with(
            model="gemini-test",
            temperature=0.1,
            api_key="request-key",
        )

    def test_create_llm_rejects_unknown_provider(self):
        with self.assertRaisesRegex(ValueError, "Unsupported LLM provider"):
            create_llm(provider="unknown")

    def test_sources_section_is_numbered_deduplicated_and_last(self):
        report = append_sources_section(
            "Research report",
            [
                {"title": "One", "url": "https://example.com/one"},
                {"title": "One duplicate", "url": "https://example.com/one"},
                {"title": "Two", "url": "https://example.com/two"},
            ],
        )

        self.assertIn("## Sources", report)
        self.assertIn("[1] One - https://example.com/one", report)
        self.assertIn("[2] Two - https://example.com/two", report)
        self.assertEqual(report.count("https://example.com/one"), 1)
        self.assertTrue(report.endswith("[2] Two - https://example.com/two"))

    def test_report_has_no_sources_section_when_search_has_no_results(self):
        report = append_sources_section("Research report", [])

        self.assertEqual(report, "Research report")

    def test_refine_citations_lists_only_cited_sources_and_renumbers(self):
        sources = [
            {"title": "One", "url": "https://example.com/one"},
            {"title": "Two", "url": "https://example.com/two"},
            {"title": "Three", "url": "https://example.com/three"},
        ]
        report, citations = refine_citations(
            "Claim A [2]. Claim B [2, 3]. Bad claim [9].",
            sources,
        )

        self.assertIn("Claim A [1]. Claim B [1, 2].", report)
        self.assertNotIn("[9]", report)
        self.assertEqual(
            [source["url"] for source in citations],
            ["https://example.com/two", "https://example.com/three"],
        )
        self.assertEqual([source["id"] for source in citations], [1, 2])
        self.assertTrue(all(source["cited"] for source in citations))
        self.assertIn("[1] Two - https://example.com/two", report)
        self.assertIn("[2] Three - https://example.com/three", report)
        self.assertNotIn("One", report)

    def test_refine_citations_lists_cited_upload_before_other_sources(self):
        sources = [
            {
                "title": "Web One",
                "url": "https://example.com/one",
                "source_tier": "primary_academic",
            },
            {
                "title": "Paper",
                "url": "/api/uploads/7/file",
                "source_tier": "user_document",
            },
            {
                "title": "Web Two",
                "url": "https://example.com/two",
                "source_tier": "secondary_web",
            },
        ]
        report, citations = refine_citations(
            "Web claim [1]. Upload claim [2]. More web [1][3].",
            sources,
        )

        self.assertIn("Upload claim [1].", report)
        self.assertIn("Web claim [2].", report)
        self.assertIn("More web [2][3].", report)
        self.assertEqual(
            [source["url"] for source in citations],
            [
                "/api/uploads/7/file",
                "https://example.com/one",
                "https://example.com/two",
            ],
        )
        self.assertEqual(citations[0]["source_tier"], "user_document")
        self.assertIn("[1] Paper - /api/uploads/7/file", report)

    def test_refine_citations_lists_all_sources_when_report_has_no_citations(self):
        report, citations = refine_citations(
            "Report without citations [7].",
            [
                {"title": "One", "url": "https://example.com/one"},
                {"title": "Two", "url": "https://example.com/two"},
            ],
        )

        self.assertNotIn("[7]", report)
        self.assertEqual(len(citations), 2)
        self.assertFalse(any(source["cited"] for source in citations))
        self.assertIn("[1] One - https://example.com/one", report)

    def test_refine_citations_removes_duplicate_urls_in_evidence(self):
        report, citations = refine_citations(
            "Claim [1].",
            [
                {"title": "One", "url": "https://example.com/one"},
                {"title": "Duplicate", "url": "https://example.com/one/"},
                {"title": "Two", "url": "https://example.com/two"},
            ],
        )

        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0]["title"], "One")
        self.assertIn("Claim [1].", report)

    def test_dedupe_results_keeps_first_result_per_url(self):
        results = dedupe_results(
            [
                {"title": "One", "url": "https://example.com/one", "snippet": "a"},
                {"title": "One again", "url": "https://example.com/one/#part", "snippet": "b"},
                {"title": "Two", "url": "https://example.com/two", "snippet": "c"},
            ]
        )

        self.assertEqual([result["title"] for result in results], ["One", "Two"])

    @patch("search_utils.requests.get")
    @patch("search_utils.trafilatura.fetch_url", return_value=None)
    @patch("search_utils.trafilatura.extract")
    def test_returns_up_to_five_results_with_required_fields(
        self, extract, fetch_url, get
    ):
        response = Mock()
        get.return_value = response
        response.json.return_value = {
            "results": [
                {
                    "title": f"Title {index}",
                    "url": f"https://example.com/{index}",
                    "content": f"Snippet {index}",
                }
                for index in range(7)
            ]
        }

        results = search_searxng("research topic")

        get.assert_called_once_with(
            "http://localhost:8080/search",
            params={"q": "research topic", "format": "json"},
            timeout=10,
        )
        response.raise_for_status.assert_called_once_with()
        self.assertEqual(len(results), 5)
        self.assertEqual(
            set(results[0]),
            {"title", "url", "snippet"},
        )
        self.assertEqual(results[0]["snippet"], "Snippet 0")
        self.assertEqual(fetch_url.call_count, 5)
        extract.assert_not_called()

    @patch("search_utils.trafilatura.extract", return_value="# Extracted heading\n\nArticle text")
    @patch("search_utils.trafilatura.fetch_url", return_value="<html>page</html>")
    @patch("search_utils.requests.get")
    def test_uses_extracted_markdown_as_page_content(self, get, fetch_url, extract):
        response = Mock()
        response.json.return_value = {
            "results": [
                {
                    "title": "Article",
                    "url": "https://example.com/article",
                    "content": "Search result fallback",
                }
            ]
        }
        get.return_value = response

        results = search_searxng("research topic")

        fetch_url.assert_called_once_with("https://example.com/article")
        extract.assert_called_once_with(
            "<html>page</html>",
            output_format="markdown",
        )
        self.assertEqual(
            results[0]["snippet"],
            "# Extracted heading\n\nArticle text",
        )

    @patch.dict(os.environ, {"SEARXNG_URL": "http://search.example.test/"})
    @patch("search_utils.requests.get")
    def test_uses_configured_searxng_base_url(self, get):
        response = Mock()
        response.json.return_value = {"results": []}
        get.return_value = response

        self.assertEqual(search_searxng("research topic"), [])

        get.assert_called_once_with(
            "http://search.example.test/search",
            params={"q": "research topic", "format": "json"},
            timeout=10,
        )

    @patch("search_utils.logger.info")
    @patch("search_utils.trafilatura.fetch_url", return_value=None)
    @patch("search_utils.requests.get")
    def test_search_timing_logs_counts_without_sensitive_content(
        self, get, _fetch_url, log_info
    ):
        response = Mock()
        response.json.return_value = {
            "results": [{
                "title": "Private title",
                "url": "https://private.example.test/article",
                "content": "Private page contents",
            }]
        }
        get.return_value = response

        search_searxng("private research query")

        records = [
            call.args[0] % call.args[1:]
            for call in log_info.call_args_list
        ]
        combined_records = "\n".join(records)
        self.assertIn("search_api_completed", combined_records)
        self.assertIn("search_page_extraction_completed", combined_records)
        self.assertIn("pages_attempted=1", combined_records)
        for private_value in (
            "private research query",
            "Private title",
            "https://private.example.test/article",
            "Private page contents",
        ):
            self.assertNotIn(private_value, combined_records)

    @patch("app_logging.logger.info")
    def test_llm_timing_logs_metrics_without_prompt_or_response(self, log_info):
        private_prompt = "Private prompt content"
        private_response = "Private model response"
        chain = Mock()
        chain.invoke.return_value = AIMessage(
            content=private_response,
            usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            response_metadata={
                "total_duration": 2_500_000_000,
                "eval_count": 7,
            },
        )

        result = invoke_with_timing(
            chain,
            "writer",
            {"messages": [HumanMessage(content=private_prompt)]},
        )

        self.assertEqual(result.content, private_response)
        chain.invoke.assert_called_once()
        log_message, *log_args = log_info.call_args.args
        record = log_message % tuple(log_args)
        self.assertIn("llm_call_completed", record)
        self.assertIn("input_tokens=11", record)
        self.assertIn("output_tokens=7", record)
        self.assertIn("eval_count", record)
        self.assertNotIn(private_prompt, record)
        self.assertNotIn(private_response, record)

    @patch("agents.academic_research_search")
    def test_researcher_prompt_contains_numbered_sources(self, search):
        sources = [
            {
                "title": "Source One",
                "url": "https://example.com/one",
                "snippet": "First source text.",
            },
            {
                "title": "Source Two",
                "url": "https://example.com/two",
                "snippet": "Second source text.",
            },
        ]
        search.invoke.return_value = json.dumps(sources)
        captured_prompts = []

        def capture_prompt(prompt):
            captured_prompts.append(prompt.to_string())
            return AIMessage(content="Research summary")

        researcher = create_research_agent(RunnableLambda(capture_prompt))
        state = {
            "messages": [HumanMessage(content="Research the topic")],
            "research_topic": "research topic",
            "next": "researcher",
            "current_agent": "start",
            "findings": {},
            "final_report": "",
        }

        result = researcher(state)

        search.invoke.assert_called_once_with({"query": "research topic"})
        self.assertIn(
            "1. Source One\nURL: https://example.com/one\nPage content: First source text.",
            captured_prompts[0],
        )
        self.assertIn(
            "2. Source Two\nURL: https://example.com/two\nPage content: Second source text.",
            captured_prompts[0],
        )
        self.assertIn("Explain the following topic using the provided evidence", captured_prompts[0])
        self.assertIn("search activity itself is not", captured_prompts[0])
        self.assertIn("part of the requested answer", captured_prompts[0])
        self.assertEqual(result["findings"]["research"]["search_results"], sources)

    def test_writer_prompt_treats_latex_braces_as_literal_text(self):
        captured_prompts = []

        def capture_prompt(prompt):
            captured_prompts.append(prompt.to_string())
            return AIMessage(content="Research report")

        writer = create_writer_agent(RunnableLambda(capture_prompt))
        state = {
            "messages": [HumanMessage(content="Research findings")],
            "research_topic": "research topic",
            "next": "writer",
            "current_agent": "analyst",
            "findings": {
                "research": {
                    "search_results": [
                        {
                            "title": "Source One",
                            "url": "https://example.com/one",
                            "snippet": "First source text.",
                        }
                    ]
                }
            },
            "final_report": "",
        }

        result = writer(state)

        self.assertTrue(result["final_report"].startswith("Research report"))
        self.assertIn("## Sources", result["final_report"])
        self.assertTrue(result["final_report"].endswith(
            "[1] Source One - https://example.com/one"
        ))
        self.assertIn("bracketed citations", captured_prompts[0])
        self.assertIn("Write a substantive report that answers this topic", captured_prompts[0])
        self.assertIn("Do not include sections or commentary about search activity", captured_prompts[0])
        self.assertIn("Prioritize information about the topic itself", captured_prompts[0])
        self.assertIn("working notes; do not turn their descriptions", captured_prompts[0])
        self.assertIn("1. Source One\nURL: https://example.com/one", captured_prompts[0])
        self.assertIn("Page content: First source text.", captured_prompts[0])
        self.assertIn(r"\begin{aligned}", captured_prompts[0])
        self.assertIn(r"\end{aligned}", captured_prompts[0])
        self.assertIn("primary_academic", captured_prompts[0])
        self.assertIn("secondary_web", captured_prompts[0])
        self.assertIn("Never fabricate citations", captured_prompts[0])

    def test_analyst_prompt_uses_numbered_retrieved_evidence(self):
        captured_prompts = []

        def capture_prompt(prompt):
            captured_prompts.append(prompt.to_string())
            return AIMessage(content="Evidence-based analysis")

        analyst = create_analyst_agent(RunnableLambda(capture_prompt))
        state = {
            "messages": [HumanMessage(content="Research findings")],
            "research_topic": "research topic",
            "next": "analyst",
            "current_agent": "researcher",
            "findings": {
                "research": {
                    "search_results": [
                        {
                            "title": "Source One",
                            "url": "https://example.com/one",
                            "snippet": "First source text.",
                        }
                    ]
                }
            },
            "final_report": "",
        }

        result = analyst(state)

        self.assertEqual(result["findings"]["analysis"]["analysis_summary"], "Evidence-based analysis")
        self.assertIn("topic-focused analysis of: research topic", captured_prompts[0])
        self.assertIn("search speed, source counts", captured_prompts[0])
        self.assertIn("primary_academic", captured_prompts[0])
        self.assertIn("secondary_web", captured_prompts[0])
        self.assertIn("never fabricate citations", captured_prompts[0].lower())
        self.assertIn(
            "1. Source One\nURL: https://example.com/one\nPage content: First source text.",
            captured_prompts[0],
        )

    def test_writer_errors_are_raised_instead_of_returned_as_reports(self):
        def raise_prompt_error(_prompt):
            raise ValueError("prompt failure")

        writer = create_writer_agent(RunnableLambda(raise_prompt_error))
        state = {
            "messages": [HumanMessage(content="Research findings")],
            "research_topic": "research topic",
            "next": "writer",
            "current_agent": "analyst",
            "findings": {},
            "final_report": "",
        }

        with self.assertRaisesRegex(RuntimeError, "Writer agent error: prompt failure"):
            writer(state)

    @patch("agents.academic_research_search")
    def test_researcher_error_is_raised_instead_of_continuing_as_report(self, search):
        search.invoke.return_value = "[]"

        def raise_prompt_error(_prompt):
            raise ValueError("researcher failure")

        researcher = create_research_agent(RunnableLambda(raise_prompt_error))
        state = {
            "messages": [HumanMessage(content="Research the topic")],
            "research_topic": "research topic",
            "next": "researcher",
            "current_agent": "start",
            "findings": {},
            "final_report": "",
        }

        with self.assertRaisesRegex(RuntimeError, "Research agent error: researcher failure"):
            researcher(state)

    @patch("agents.academic_research_search")
    def test_quota_error_is_propagated_to_stop_the_workflow(self, search):
        search.invoke.return_value = "[]"

        class QuotaError(Exception):
            code = 429

        def raise_quota_error(_prompt):
            raise QuotaError("RESOURCE_EXHAUSTED: quota exceeded")

        researcher = create_research_agent(RunnableLambda(raise_quota_error))
        state = {
            "messages": [HumanMessage(content="Research the topic")],
            "research_topic": "research topic",
            "next": "researcher",
            "current_agent": "start",
            "findings": {},
            "final_report": "",
        }

        with self.assertRaisesRegex(APITokenLimitError, "quota or token limit"):
            researcher(state)

    @patch("agents.compile_research_team")
    def test_cancellation_stops_before_requesting_the_next_graph_step(self, compile_graph):
        cancel_event = Event()
        research_state = {
            "messages": [],
            "research_topic": "research topic",
            "next": "supervisor",
            "current_agent": "researcher",
            "findings": {},
            "final_report": "",
        }

        class FakeGraph:
            def stream(self, *_args, **_kwargs):
                yield {"researcher": research_state}
                raise AssertionError("cancelled workflow must not request another step")

        compile_graph.return_value = FakeGraph()

        result = run_research_team(
            "research topic",
            callback=lambda _state: cancel_event.set(),
            cancel_event=cancel_event,
        )

        self.assertTrue(result["cancelled"])


class TieredResearchSearchTests(unittest.TestCase):
    def _response(self, results):
        response = Mock()
        response.json.return_value = {"results": results}
        return response

    def _raw(self, title, url, engine="arxiv"):
        return {
            "title": title,
            "url": url,
            "content": f"{title} snippet",
            "engine": engine,
        }

    @patch("search_utils.requests.get")
    def test_primary_tier_uses_academic_engines_and_tags_results(self, get):
        get.return_value = self._response(
            [
                self._raw(f"Paper {index}", f"https://arxiv.org/abs/{index}")
                for index in range(3)
            ]
        )

        results = tiered_research_search("graph neural networks")

        self.assertEqual(len(results), 3)
        get.assert_called_once()
        _, kwargs = get.call_args
        self.assertEqual(kwargs["params"]["q"], "graph neural networks")
        self.assertEqual(kwargs["params"]["format"], "json")
        self.assertEqual(kwargs["params"]["categories"], "science")
        self.assertEqual(
            kwargs["params"]["engines"],
            "arxiv,google scholar,semantic scholar,crossref",
        )
        for result in results:
            self.assertEqual(
                set(result),
                {"title", "url", "snippet", "engine", "source_tier"},
            )
            self.assertEqual(result["source_tier"], "primary_academic")
            self.assertEqual(result["engine"], "arxiv")
            self.assertEqual(result["snippet"], f"{result['title']} snippet")

    @patch("search_utils.requests.get")
    def test_fallback_runs_below_minimum_and_drops_low_value_domains(self, get):
        def fake_get(_url, params=None, timeout=None):
            query = params["q"]
            if params["engines"].startswith("arxiv"):
                if "site:" in query:
                    return self._response([])
                return self._response(
                    [
                        self._raw(
                            "Only paper",
                            "https://ieeexplore.ieee.org/document/1",
                            "google scholar",
                        )
                    ]
                )
            return self._response(
                [
                    self._raw("Pin", "https://www.pinterest.com/pin/1", "duckduckgo"),
                    self._raw("Question", "https://www.quora.com/q/1", "duckduckgo"),
                    self._raw("Thread", "https://www.reddit.com/r/x", "duckduckgo"),
                    self._raw("General", "https://example.org/page", "duckduckgo"),
                    self._raw("Nature paper", "https://www.nature.com/articles/1", "brave"),
                ]
            )

        get.side_effect = fake_get

        results = tiered_research_search("topic", min_academic_results=3)

        self.assertEqual(get.call_count, 3)
        engines = [call.kwargs["params"]["engines"] for call in get.call_args_list]
        self.assertEqual(
            engines[0], "arxiv,google scholar,semantic scholar,crossref"
        )
        self.assertEqual(engines[2], "duckduckgo,brave,wikipedia")
        targeted_query = get.call_args_list[1].kwargs["params"]["q"]
        self.assertIn("site:ieeexplore.ieee.org", targeted_query)
        self.assertIn("site:dl.acm.org", targeted_query)
        self.assertIn("site:link.springer.com", targeted_query)

        urls = [result["url"] for result in results]
        self.assertNotIn("https://www.pinterest.com/pin/1", urls)
        self.assertNotIn("https://www.quora.com/q/1", urls)
        self.assertNotIn("https://www.reddit.com/r/x", urls)
        self.assertIn("https://example.org/page", urls)

        tiers = {result["url"]: result["source_tier"] for result in results}
        self.assertEqual(
            tiers["https://ieeexplore.ieee.org/document/1"],
            "primary_academic",
        )
        self.assertEqual(
            tiers["https://www.nature.com/articles/1"], "secondary_web"
        )
        self.assertLess(
            urls.index("https://www.nature.com/articles/1"),
            urls.index("https://example.org/page"),
        )

    @patch("search_utils.requests.get")
    def test_general_info_sites_rank_after_related_web_articles(self, get):
        def fake_get(_url, params=None, timeout=None):
            if params["engines"].startswith("arxiv"):
                return self._response([])
            return self._response(
                [
                    self._raw(
                        "Wiki",
                        "https://en.wikipedia.org/wiki/Topic",
                        "wikipedia",
                    ),
                    self._raw(
                        "Article",
                        "https://example.org/article",
                        "duckduckgo",
                    ),
                ]
            )

        get.side_effect = fake_get

        results = tiered_research_search("topic")

        urls = [result["url"] for result in results]
        self.assertLess(
            urls.index("https://example.org/article"),
            urls.index("https://en.wikipedia.org/wiki/Topic"),
        )

    def test_upload_source_is_top_priority(self):
        upload_source = build_upload_source(
            {"id": 4, "filename": "paper.pdf", "text": "Paper body"}
        )

        self.assertEqual(upload_source["source_tier"], "user_document")
        self.assertEqual(upload_source["url"], "/api/uploads/4/file")
        self.assertEqual(upload_source["engine"], "user_upload")
        self.assertEqual(upload_source["snippet"], "Paper body")
        self.assertLess(
            source_rank(upload_source),
            source_rank(
                {
                    "url": "https://arxiv.org/abs/1",
                    "source_tier": "primary_academic",
                }
            ),
        )
        self.assertLess(
            source_rank(
                {"url": "https://example.org/article", "source_tier": "secondary_web"}
            ),
            source_rank(
                {
                    "url": "https://en.wikipedia.org/wiki/A",
                    "source_tier": "secondary_web",
                }
            ),
        )

    @patch("agents.academic_research_search")
    def test_researcher_uses_uploaded_pdf_first_even_without_web_results(self, search):
        search.invoke.return_value = "[]"
        upload_source = build_upload_source(
            {
                "id": 7,
                "filename": "effectuation.pdf",
                "text": "Effectuation is a logic of non-predictive control.",
            }
        )
        captured_prompts = []

        def capture_prompt(prompt):
            captured_prompts.append(prompt.to_string())
            return AIMessage(content="Findings")

        researcher = create_research_agent(RunnableLambda(capture_prompt))
        state = {
            "messages": [HumanMessage(content="Research the topic")],
            "research_topic": "effectuation",
            "uploaded_sources": [upload_source],
            "next": "researcher",
            "current_agent": "start",
            "findings": {},
            "final_report": "",
        }

        result = researcher(state)

        prompt = captured_prompts[0]
        self.assertIn("Source tier: user_document", prompt)
        self.assertIn("Effectuation is a logic of non-predictive control.", prompt)
        self.assertIn("user_document", prompt)
        self.assertIn("not enough valid information", prompt)
        self.assertEqual(
            result["findings"]["research"]["search_results"][0]["source_tier"],
            "user_document",
        )

    @patch("search_utils.requests.get")
    def test_deduplicates_by_url_and_keeps_primary_tier(self, get):
        def fake_get(_url, params=None, timeout=None):
            if params["engines"].startswith("arxiv"):
                return self._response(
                    [self._raw("Paper", "https://example.org/paper", "arxiv")]
                )
            return self._response(
                [self._raw("Same page", "https://example.org/paper/", "duckduckgo")]
            )

        get.side_effect = fake_get

        results = tiered_research_search("topic")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source_tier"], "primary_academic")

    @patch("search_utils.requests.get")
    def test_primary_error_falls_back_without_raising(self, get):
        def fake_get(_url, params=None, timeout=None):
            if params["engines"].startswith("arxiv"):
                raise requests.exceptions.ConnectionError("connection refused")
            return self._response(
                [self._raw("General", "https://example.org/page", "duckduckgo")]
            )

        get.side_effect = fake_get

        results = tiered_research_search("topic")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source_tier"], "secondary_web")

    @patch(
        "search_utils.requests.get",
        side_effect=requests.exceptions.Timeout("timeout"),
    )
    def test_all_requests_failing_returns_empty_list(self, _get):
        self.assertEqual(tiered_research_search("topic"), [])

    def test_empty_topic_returns_empty_list(self):
        self.assertEqual(tiered_research_search("   "), [])

    @patch("search_utils.tiered_research_search")
    def test_tool_returns_json_list_and_describes_fallback(self, search):
        search.return_value = [
            {
                "title": "Paper",
                "url": "https://arxiv.org/abs/1",
                "snippet": "Text",
                "engine": "arxiv",
                "source_tier": "primary_academic",
            }
        ]

        raw_results = academic_research_search.invoke({"query": "topic"})

        self.assertEqual(json.loads(raw_results), search.return_value)
        description = academic_research_search.description.lower()
        self.assertIn("peer-reviewed", description)
        self.assertIn("fall", description)
        self.assertIn("cite only urls", description)

    @patch("agents.academic_research_search")
    def test_researcher_prompt_labels_source_tiers(self, search):
        search.invoke.return_value = json.dumps(
            [
                {
                    "title": "Paper",
                    "url": "https://arxiv.org/abs/1",
                    "snippet": "Paper text.",
                    "engine": "arxiv",
                    "source_tier": "primary_academic",
                },
                {
                    "title": "Blog",
                    "url": "https://example.org/blog",
                    "snippet": "Blog text.",
                    "engine": "duckduckgo",
                    "source_tier": "secondary_web",
                },
            ]
        )
        captured_prompts = []

        def capture_prompt(prompt):
            captured_prompts.append(prompt.to_string())
            return AIMessage(content="Findings")

        researcher = create_research_agent(RunnableLambda(capture_prompt))
        state = {
            "messages": [HumanMessage(content="Research the topic")],
            "research_topic": "research topic",
            "next": "researcher",
            "current_agent": "start",
            "findings": {},
            "final_report": "",
        }

        researcher(state)

        prompt = captured_prompts[0]
        self.assertIn("Source tier: primary_academic", prompt)
        self.assertIn("Source tier: secondary_web", prompt)
        self.assertIn("Base core claims primarily on", prompt)
        self.assertIn("A general web source", prompt)
        self.assertIn("Never fabricate citations", prompt)

    def test_researcher_continues_when_search_tool_fails(self):
        def capture_prompt(prompt):
            return AIMessage(content="Findings without sources")

        researcher = create_research_agent(RunnableLambda(capture_prompt))
        state = {
            "messages": [HumanMessage(content="Research the topic")],
            "research_topic": "research topic",
            "next": "researcher",
            "current_agent": "start",
            "findings": {},
            "final_report": "",
        }

        with patch("agents.academic_research_search") as search:
            search.invoke.side_effect = RuntimeError("searxng down")
            result = researcher(state)

        self.assertEqual(result["findings"]["research"]["search_results"], [])
        self.assertEqual(
            result["findings"]["research"]["research_overview"],
            "Findings without sources",
        )


class RagEvidenceTests(unittest.TestCase):
    @patch("rag.OllamaEmbeddings", side_effect=RuntimeError("ollama down"))
    def test_plain_evidence_keeps_upload_text_when_embeddings_fail(self, _embeddings):
        upload_source = build_upload_source(
            {
                "id": 1,
                "filename": "paper.pdf",
                "text": "Abstract detail. " * 600 + "FINAL FINDING AT END",
            }
        )
        web_source = {
            "title": "Blog",
            "url": "https://example.org/blog",
            "snippet": "Blog snippet",
            "source_tier": "secondary_web",
        }

        evidence = retrieve_evidence("topic", [upload_source, web_source])

        self.assertIn("Source tier: user_document", evidence)
        self.assertIn("Abstract detail.", evidence)
        self.assertIn("FINAL FINDING AT END", evidence)
        self.assertIn("Blog snippet", evidence)

    @patch(
        "rag.OllamaEmbeddings",
        side_effect=RuntimeError("model 'nomic-embed-text' not found"),
    )
    def test_missing_embedding_model_reports_warning_and_plain_fallback(
        self, _embeddings
    ):
        upload_source = build_upload_source(
            {"id": 3, "filename": "paper.pdf", "text": "Uploaded paper text."}
        )
        warnings = []

        evidence = retrieve_evidence(
            "topic", [upload_source], on_warning=warnings.append
        )

        self.assertIn("Uploaded paper text.", evidence)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["reason"], "model_missing")
        self.assertIn("nomic-embed-text", warnings[0]["message"])
        self.assertIn("ollama pull nomic-embed-text", warnings[0]["message"])

    @patch("rag.OllamaEmbeddings")
    def test_upload_chunks_are_kept_even_when_web_chunks_score_higher(
        self, embeddings_cls
    ):
        upload_source = build_upload_source(
            {
                "id": 2,
                "filename": "paper.pdf",
                "text": "Uploaded paper body about effectuation. " * 120,
            }
        )
        web_sources = [
            {
                "title": f"Web {index}",
                "url": f"https://example.org/{index}",
                "snippet": "Web snippet text.",
                "source_tier": "secondary_web",
            }
            for index in range(8)
        ]
        embedder = Mock()
        embedder.embed_documents.side_effect = lambda chunks: [
            [0.0, 1.0] if "Uploaded paper" in chunk else [1.0, 0.0]
            for chunk in chunks
        ]
        embedder.embed_query.return_value = [1.0, 0.0]
        embeddings_cls.return_value = embedder

        evidence = retrieve_evidence("topic", [upload_source] + web_sources)

        self.assertIn("Source tier: user_document", evidence)
        self.assertIn("Uploaded paper body about effectuation.", evidence)
        self.assertLess(
            evidence.index("Source tier: user_document"),
            evidence.index("Source tier: secondary_web"),
        )


class ResearchPlanAgentTests(unittest.TestCase):
    @patch("agents.create_llm")
    def test_plan_prompt_targets_researchers_and_refines_citations(self, create_llm):
        captured = {}

        def fake_llm(prompt):
            captured["prompt"] = prompt.to_string()
            return AIMessage(content="## Problem Statement\n\nGuidance [1] and bad [9].")

        create_llm.return_value = RunnableLambda(fake_llm)
        result = generate_research_plan(
            topic="Solar power",
            history="User question: Solar power",
            sources=[
                {"title": "Source One", "url": "https://example.com/one"},
                {"title": "Source Two", "url": "https://example.com/two"},
            ],
            provider="ollama",
            model="qwen3.5:4b",
        )

        prompt = captured["prompt"]
        self.assertIn("M.Tech and PhD students", prompt)
        self.assertIn("academic scholars", prompt)
        self.assertIn("independent researchers", prompt)
        self.assertIn("Problem Statement", prompt)
        self.assertIn("guidance only", prompt.lower())
        self.assertIn("do not carry out the research", prompt.lower())
        self.assertIn("1. Source One\nURL: https://example.com/one", prompt)
        self.assertIn("2. Source Two\nURL: https://example.com/two", prompt)
        self.assertIn("Topic: Solar power", prompt)
        self.assertIn("[1]", result["content"])
        self.assertNotIn("[9]", result["content"])
        self.assertIn("## Sources", result["content"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertTrue(result["citations"][0]["cited"])

    @patch("agents.create_llm")
    def test_plan_without_sources_strips_citations(self, create_llm):
        captured = {}

        def fake_llm(prompt):
            captured["prompt"] = prompt.to_string()
            return AIMessage(content="## Problem Statement\n\nGuidance [1].")

        create_llm.return_value = RunnableLambda(fake_llm)
        result = generate_research_plan(topic="Solar power", sources=[], provider="ollama")

        self.assertIn("No sources were supplied for this chat.", captured["prompt"])
        self.assertNotIn("[1]", result["content"])
        self.assertEqual(result["citations"], [])

    @patch("agents.create_llm")
    def test_plan_errors_are_raised(self, create_llm):
        def raise_error(_prompt):
            raise ValueError("planner failure")

        create_llm.return_value = RunnableLambda(raise_error)

        with self.assertRaisesRegex(RuntimeError, "Research plan error: planner failure"):
            generate_research_plan(topic="Solar power", sources=[], provider="ollama")


if __name__ == "__main__":
    unittest.main()
