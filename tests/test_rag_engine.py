"""
ButcherAI - RAG Engine Tests
============================
Tests for RAG engine including retrieval accuracy, embedding quality,
and retrieval performance.
"""

import unittest
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase1_rag_engine import ButcherAIRAG

class TestRAGEngine(unittest.TestCase):
    """Test RAG engine functionality."""

    @classmethod
    def setUpClass(cls):
        """Set up RAG engine for testing."""
        cls.rag = ButcherAIRAG()
        cls.rag.initialize()

    def test_rag_initialization(self):
        """Test that RAG engine initializes correctly."""
        self.assertIsNotNone(self.rag)
        self.assertTrue(self.rag.initialized)

    def test_rag_retrieval(self):
        """Test that RAG retrieval returns results."""
        question = "ما هي نسبة استفادة البقري البلدي؟"
        results = self.rag.query(question, n_results=5)

        self.assertIsNotNone(results)
        self.assertGreater(len(results), 0)
        self.assertIn("dk_yield_cattle", [r["doc_id"] for r in results])

    def test_rag_retrieval_accuracy(self):
        """Test RAG retrieval accuracy with known questions."""
        test_cases = [
            ("ما هي نسبة استفادة البقري البلدي؟", "dk_yield_cattle"),
            ("كم نسبة استفادة الضاني؟", "dk_yield_lamb"),
            ("كم يزيد الطلب في رمضان؟", "dk_ramadan_demand"),
            ("ما هو مضاعف الطلب في عيد الأضحى؟", "dk_eid_adha"),
            ("ما هو الهامش الصحي للفيليه؟", "dk_margins"),
            ("كيف أحسب WAC؟", "dk_wac_analysis"),
            ("كم مدة صلاحية اللحم الطازج؟", "dk_inventory_rules"),
            ("What is the demand pattern on Fridays?", "dk_friday_pattern"),
        ]

        passed = 0
        total = len(test_cases)

        for question, expected_doc_id in test_cases:
            results = self.rag.query(question, n_results=5)
            doc_ids = [r["doc_id"] for r in results]
            if expected_doc_id in doc_ids:
                passed += 1

        accuracy = passed / total if total > 0 else 0
        print(f"\nRAG Retrieval Accuracy: {accuracy:.2%} ({passed}/{total})")
        self.assertGreaterEqual(accuracy, 0.5, f"RAG accuracy too low: {accuracy:.2%}")

    def test_rag_response_time(self):
        """Test RAG retrieval response time."""
        question = "ما هي نسبة استفادة البقري البلدي؟"

        start_time = time.time()
        results = self.rag.query(question, n_results=5)
        elapsed_time = time.time() - start_time

        self.assertLess(elapsed_time, 5.0, f"RAG retrieval too slow: {elapsed_time:.2f}s")
        print(f"RAG retrieval time: {elapsed_time:.3f}s")

    def test_rag_with_empty_query(self):
        """Test RAG with empty query."""
        results = self.rag.query("", n_results=5)
        self.assertIsInstance(results, list)

    def test_rag_with_nonexistent_doc(self):
        """Test RAG with non-existent document query."""
        question = "هذا السؤال غير موجود في أي مستند"
        results = self.rag.query(question, n_results=5)
        self.assertIsInstance(results, list)


if __name__ == "__main__":
    unittest.main()