import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents import create_research_team_graph_diagram


class AgentGraphTests(unittest.TestCase):
    @patch("agents.create_llm", side_effect=AssertionError("LLM must not be created"))
    def test_graph_diagram_contains_all_agents_without_creating_an_llm(self, _):
        diagram = create_research_team_graph_diagram()

        for node in ("researcher", "analyst", "writer", "supervisor"):
            self.assertIn(node, diagram)


if __name__ == "__main__":
    unittest.main()
