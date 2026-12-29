import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.runnables import RunnableLambda

from agents import create_research_team_graph, run_research_team


class AgentGraphTests(unittest.TestCase):
    @patch("agents.create_llm")
    def test_graph_is_linear_without_supervisor(self, create_llm):
        create_llm.return_value = RunnableLambda(lambda prompt: "ok")

        graph = create_research_team_graph(provider="ollama")

        nodes = set(graph.nodes)
        self.assertTrue({"researcher", "analyst", "writer"}.issubset(nodes))
        self.assertNotIn("supervisor", nodes)

    @patch("agents.compile_research_team")
    def test_follow_up_history_and_chat_topic_reach_the_graph(self, compile_graph):
        captured = {}

        class FakeGraph:
            def stream(self, initial_state, config=None):
                captured["state"] = initial_state
                yield {
                    "writer": {
                        **initial_state,
                        "current_agent": "writer",
                        "findings": {},
                        "final_report": "Report [1]",
                    }
                }

        compile_graph.return_value = FakeGraph()

        result = run_research_team(
            "Tell me more about costs",
            provider="ollama",
            model="qwen3.5:4b",
            api_key="secret-key",
            history="User question: Solar power\nAssistant answer excerpt: ...",
            chat_topic="Solar power",
        )

        self.assertEqual(result["final_report"], "Report [1]")
        self.assertEqual(captured["state"]["history"], "User question: Solar power\nAssistant answer excerpt: ...")
        self.assertEqual(captured["state"]["chat_topic"], "Solar power")
        self.assertEqual(captured["state"]["research_topic"], "Tell me more about costs")
        self.assertEqual(compile_graph.call_args.kwargs["api_key"], "secret-key")


if __name__ == "__main__":
    unittest.main()
