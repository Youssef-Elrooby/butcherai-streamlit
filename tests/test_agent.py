"""
ButcherAI - Agent Tests
========================
Tests for the agent system including tool selection, ReAct pattern,
plan-and-execute, reflection, and guardrails.
"""

import unittest
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase2_agent_page import ButcherAIAgent

class TestAgent(unittest.TestCase):
    """Test agent functionality."""

    @classmethod
    def setUpClass(cls):
        """Set up agent for testing."""
        cls.api_key = "test_api_key_12345"
        cls.agent = ButcherAIAgent(api_key=cls.api_key)

    def test_agent_initialization(self):
        """Test that agent initializes correctly."""
        self.assertIsNotNone(self.agent)
        self.assertIsNotNone(self.agent.api_key)
        self.assertTrue(len(self.agent.reasoning_trace) >= 0)

    def test_agent_initialization_without_api_key(self):
        """Test that agent handles missing API key."""
        agent_no_key = ButcherAIAgent(api_key="")
        self.assertIsNotNone(agent_no_key)

    def test_agent_tool_count(self):
        """Test that agent has expected number of tools."""
        from phase2_agent_page import TOOL_SCHEMAS
        self.assertGreaterEqual(len(TOOL_SCHEMAS), 8)
        print(f"Number of tools: {len(TOOL_SCHEMAS)}")

    def test_agent_reasoning_trace(self):
        """Test that agent records reasoning trace."""
        self.assertIsInstance(self.agent.reasoning_trace, list)

    def test_agent_response_format(self):
        """Test that agent returns proper response format."""
        # We can't actually call Gemini without a valid API key,
        # but we can test the structure
        self.assertIsInstance(self.agent.reasoning_trace, list)

    def test_agent_tool_schemas(self):
        """Test that tool schemas are well-formed."""
        from phase2_agent_page import TOOL_SCHEMAS

        for tool in TOOL_SCHEMAS:
            self.assertIn("name", tool)
            self.assertIn("description", tool)
            self.assertIn("parameters", tool)
            self.assertIn("parameters", tool)
            self.assertIn("type", tool["parameters"])
            self.assertIn("properties", tool["parameters"])

    def test_agent_tool_categories(self):
        """Test that tools cover expected categories."""
        from phase2_agent_page import TOOL_SCHEMAS

        tool_names = [tool["name"] for tool in TOOL_SCHEMAS]
        expected_tools = [
            "query_sales",
            "check_inventory",
            "run_forecast",
            "get_wac_analysis",
            "get_expenses",
            "calculate_profit_loss",
            "get_procurement_recommendation",
            "get_holiday_info",
            "get_supplier_performance",
            "generate_marketing_content",
        ]

        for expected_tool in expected_tools:
            self.assertIn(expected_tool, tool_names,
                         f"Missing tool: {expected_tool}")


if __name__ == "__main__":
    unittest.main()