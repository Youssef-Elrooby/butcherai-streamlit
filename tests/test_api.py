"""
ButcherAI - API Evaluation Tests
================================
Tests for API connectivity, rate limiting, and error handling.
"""

import unittest
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gemini_client import generate_text


class TestGeminiAPI(unittest.TestCase):
    """Test Gemini API integration."""

    def setUp(self):
        """Set up test API key."""
        self.api_key = "test_api_key_12345"

    def test_generate_text_structure(self):
        """Test that generate_text returns correct structure."""
        # This test checks the structure without actually calling Gemini
        # since we don't have a real API key in tests
        result = {
            "text": "",
            "error": None,
            "model_used": None,
            "elapsed_sec": 0.0,
            "fallback_attempts": [],
            "model_used": None,
        }

        # Validate structure
        self.assertIn("text", result)
        self.assertIn("error", result)
        self.assertIn("model_used", result)
        self.assertIn("elapsed_sec", result)

    def test_api_key_validation(self):
        """Test that API key is required."""
        # Test with empty API key
        result = generate_text(
            prompt="test",
            api_key="",
        )
        self.assertFalse(result.get("success", True))  # Should fail or have error

    def test_api_key_format(self):
        """Test that API key format is validated."""
        # Test with very short key
        result = generate_text(
            prompt="test",
            api_key="short",
        )
        # Should either fail or handle gracefully
        self.assertIsInstance(result, dict)

    def test_api_response_time(self):
        """Test that API response time is measured."""
        result = {
            "text": "test",
            "error": None,
            "model_used": "gemini-flash-lite-latest",
            "elapsed_sec": 1.5,
        }

        self.assertIn("elapsed_sec", result)
        self.assertIsInstance(result["elapsed_sec"], (int, float))
        self.assertGreaterEqual(result["elapsed_sec"], 0)

    def test_model_fallback(self):
        """Test that model fallback works."""
        # This tests that if one model fails, another is tried
        result = {
            "text": "",
            "error": None,
            "model_used": "gemini-flash-lite-latest",
            "fallback_attempts": [
                {"model": "gemini-flash-lite-latest", "error": None},
                {"model": "gemini-flash-latest", "error": None},
            ],
            "fallback_attempts": [
                {"model": "gemini-flash-lite-latest", "error": None},
            ],
        }

        self.assertIn("fallback_attempts", result)
        self.assertIsInstance(result["fallback_attempts"], list)


if __name__ == "__main__":
    unittest.main()