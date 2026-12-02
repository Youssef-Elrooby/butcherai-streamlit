"""
ButcherAI - Multi-Agent Tests
============================
Tests for multi-agent architecture including orchestrator,
specialist agents, and agent-to-agent communication.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase4_multi_agent import (
    SPECIALIST_AGENTS,
    get_specialist_agents,
    _route,
    OrchestratorAgent,
    SpecialistAgent,
)


class TestMultiAgent(unittest.TestCase):
    """Test multi-agent system."""

    def test_specialist_agents_defined(self):
        """Test that specialist agents are defined."""
        self.assertGreater(len(SPECIALIST_AGENTS), 0)

        expected_agents = ["inventory", "sales", "procurement"]
        for agent_role in expected_agents:
            self.assertIn(agent_role, SPECIALIST_AGENTS)

    def test_specialist_agent_structure(self):
        """Test that each specialist agent has required fields."""
        for role, config in SPECIALIST_AGENTS.items():
            self.assertIn("name", config)
            self.assertIn("name_ar", config)
            self.assertIn("description", config)
            self.assertIn("system_prompt", config)
            self.assertIn("tools", config)
            self.assertIsInstance(config["tools"], list)
            self.assertGreater(len(config["tools"]), 0)

    def test_get_specialist_agents(self):
        """Test get_specialist_agents function."""
        agents = get_specialist_agents()
        self.assertIsInstance(agents, dict)
        self.assertGreater(len(agents), 0)

    def test_route_function(self):
        """Test the router function."""
        # Test inventory query
        agents, reason = _route("كم مخزوني؟")
        self.assertIn("inventory", agents)

        # Test sales query
        agents, reason = _route("ما هي المبيعات؟")
        self.assertIn("sales", agents)

        # Test procurement query
        agents, reason = _route("ماذا أشتري؟")
        self.assertIn("procurement", agents)

        # Test general query
        agents, reason = _route("مرحبا")
        self.assertGreater(len(agents), 0)

    def test_orchestrator_initialization(self):
        """Test that orchestrator initializes correctly."""
        orchestrator = OrchestratorAgent(api_key="test_key")
        self.assertIsNotNone(orchestrator)
        self.assertIsNotNone(orchestrator.api_key)
        self.assertIsNotNone(orchestrator.blackboard)
        self.assertIsNotNone(orchestrator.messenger)

    def test_orchestrator_routing(self):
        """Test orchestrator routing logic."""
        orchestrator = OrchestratorAgent(api_key="test_key")

        # Test inventory routing
        agents, reason = orchestrator._route("كم مخزوني؟")
        self.assertIn("inventory", agents)

        # Test sales routing
        agents, reason = orchestrator._route("ما هي المبيعات؟")
        self.assertIn("sales", agents)

        # Test procurement routing
        agents, reason = orchestrator._route("ماذا أشتري؟")
        self.assertIn("procurement", agents)

    def test_agent_communication(self):
        """Test agent-to-agent communication."""
        orchestrator = OrchestratorAgent(api_key="test_key")
        messenger = orchestrator.messenger

        self.assertIsNotNone(messenger)
        self.assertEqual(len(messenger.message_log), 0)

        # Send a test message
        messenger.send_request(
            from_agent="procurement",
            to_agent="inventory",
            request="What is current stock?",
            session_id="test_session_1"
        )

        messages = messenger.get_message_log("test_session_1")
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["from"], "procurement")
        self.assertEqual(messages[0]["to"], "inventory")

    def test_shared_blackboard(self):
        """Test shared blackboard functionality."""
        orchestrator = OrchestratorAgent(api_key="test_key")
        blackboard = orchestrator.blackboard

        # Write to blackboard
        blackboard.write(
            agent="inventory_agent",
            key="stock_level",
            value={"lamb": 50, "lamb_cuts": 30},
            session_id="test_session_1"
        )

        # Read from blackboard
        result = blackboard.read("stock_level", "test_session_1")
        self.assertIsNotNone(result)
        self.assertEqual(result["agent"], "inventory_agent")
        self.assertEqual(result["value"]["lamb"], 50)

    def test_shared_blackboard_read_all(self):
        """Test reading all blackboard entries."""
        orchestrator = OrchestratorAgent(api_key="test_key")
        blackboard = orchestrator.blackboard

        # Write multiple entries
        blackboard.write("agent1", "key1", "value1", "session_1")
        blackboard.write("agent2", "key2", "value2", "session_1")

        all_results = blackboard.read_all("session_1")
        self.assertEqual(len(all_results), 2)

    def test_shared_blackboard_clear(self):
        """Test clearing shared blackboard."""
        orchestrator = OrchestratorAgent(api_key="test_key")
        blackboard = orchestrator.blackboard

        blackboard.write("agent1", "key1", "value1", "session_1")
        blackboard.clear_session("session_1")

        results = blackboard.read_all("session_1")
        self.assertEqual(len(results), 0)


if __name__ == "__main__":
    unittest.main()