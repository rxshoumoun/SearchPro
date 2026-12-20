import os
import sys
from threading import Event
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
    run_research_team,
)
from search_utils import append_sources_section, search_searxng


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

    @patch("agents.search_searxng")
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
        search.return_value = sources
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

        search.assert_called_once_with("research topic")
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

    @patch("agents.search_searxng", return_value=[])
    def test_quota_error_is_propagated_to_stop_the_workflow(self, _search):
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


if __name__ == "__main__":
    unittest.main()
