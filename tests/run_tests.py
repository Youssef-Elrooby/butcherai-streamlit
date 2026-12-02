"""
ButcherAI - Test Runner
=======================
Runs all evaluation tests and produces a comprehensive report.

Usage:
    python run_tests.py                    # Run all tests
    python run_tests.py --test database    # Run specific test module
    python run_tests.py --report           # Generate HTML report
"""

import unittest
import sys
import os
import json
import time
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import test modules
from evaluation_harness import (
    evaluate_rag_retrieval,
    evaluate_agent_tool_selection,
    RAG_GOLDEN_TESTS,
    AGENT_GOLDEN_TESTS,
)

# Import custom test modules
from tests.test_database import TestDatabase
from tests.test_rag_engine import TestRAGEngine
from tests.test_agent import TestAgent
from tests.test_multi_agent import TestMultiAgent
from tests.test_ocr import TestOCR
from tests.test_api import TestGeminiAPI


def run_all_tests(verbose=True):
    """Run all tests and return results."""
    print("=" * 70)
    print("ButcherAI Test Suite")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python Version: {sys.version}")
    print("=" * 70)
    print()

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    test_classes = [
        TestDatabase,
        TestRAGEngine,
        TestAgent,
        TestMultiAgent,
        TestOCR,
        TestGeminiAPI,
    ]

    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2 if verbose else 1)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests Run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success Rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%" if result.testsRun > 0 else "0%")
    print("=" * 70)

    return result


def run_specific_test(test_name):
    """Run a specific test module."""
    print(f"Running test: {test_name}")
    print("=" * 60)

    test_map = {
        "database": TestDatabase,
        "rag": TestRAGEngine,
        "agent": TestAgent,
        "multi_agent": TestMultiAgent,
        "ocr": TestOCR,
        "api": TestGeminiAPI,
    }

    if test_name not in test_map:
        print(f"Unknown test: {test_name}")
        print(f"Available tests: {', '.join(test_map.keys())}")
        return None

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(test_map[test_name]))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 60)
    print(f"Results for {test_name}:")
    print(f"  Tests Run: {result.testsRun}")
    print(f"  Failures: {len(result.failures)}")
    print(f"  Errors: {len(result.errors)}")

    return result


def generate_report(result, output_file="eval_reports/test_report.json"):
    """Generate JSON report from test results."""
    import os

    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    report = {
        "timestamp": datetime.now().isoformat(),
        "total_tests": result.testsRun,
        "passed": result.testsRun - len(result.failures) - len(result.errors),
        "failed": len(result.failures),
        "errors": len(result.errors),
        "success_rate": round((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100, 2) if result.testsRun > 0 else 0,
        "failures": [
            {
                "test": str(r[0]),
                "error": str(r[1]),
            }
            for r in result.failures
        ],
        "errors": [
            {
                "test": str(r[0]),
                "error": str(r[1]),
            }
            for r in result.errors
        ],
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nReport saved to: {output_file}")
    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ButcherAI Test Runner")
    parser.add_argument("--test", type=str, help="Run specific test module")
    parser.add_argument("--report", action="store_true", help="Generate JSON report")
    parser.add_argument("--report-file", type=str, default="eval_reports/test_report.json", help="Report output file")

    args = parser.parse_args()

    if args.test:
        result = run_specific_test(args.test)
    else:
        result = run_all_tests()

    if args.report and result:
        generate_report(result, args.report_file)

    return result


if __name__ == "__main__":
    result = main()
    sys.exit(0 if result.wasSuccessful() else 1)