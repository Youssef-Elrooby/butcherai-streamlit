"""
ButcherAI - Complete Test Runner
=================================
Complete test runner that executes all test suites and generates reports.

Usage:
    python run_all_tests.py                    # Run all tests
    python run_all_tests.py --test database    # Run specific test
    python run_all_tests.py --report           # Generate HTML/JSON report
    python run_all_tests.py --verbose          # Verbose output
"""

import sys
import os
import argparse
import json
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import test modules
from tests import (
    TestDatabase,
    TestRAGEngine,
    TestAgent,
    TestMultiAgent,
    TestOCR,
    TestGeminiAPI,
    TestUI,
)

import unittest


class TestRunner:
    """Test runner for ButcherAI project."""

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.results = {}
        self.total_tests = 0
        self.total_passed = 0
        self.total_failed = 0
        self.total_errors = 0

    def run_all_tests(self):
        """Run all test suites."""
        print("=" * 70)
        print("ButcherAI Test Suite")
        print("=" * 70)
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Python Version: {sys.version}")
        print("=" * 70)
        print()

        test_classes = [
            ("Database Tests", TestDatabase),
            ("RAG Engine Tests", TestRAGEngine),
            ("Agent Tests", TestAgent),
            ("Multi-Agent Tests", TestMultiAgent),
            ("OCR Tests", TestOCR),
            ("API Tests", TestGeminiAPI),
            ("UI Tests", TestUI),
        ]

        for test_name, test_class in test_classes:
            result = self._run_test_suite(test_name, test_class)
            self.results[test_name] = result

        self._print_summary()
        return self.results

    def _run_test_suite(self, name, test_class):
        """Run a single test suite."""
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromTestCase(test_class)
        runner = unittest.TextTestRunner(verbosity=2 if self.verbose else 1)
        result = runner.run(suite)

        self.total_tests += result.testsRun
        self.total_passed += result.testsRun - len(result.failures) - len(result.errors)
        self.total_failed += len(result.failures)
        self.total_errors += len(result.errors)

        return {
            "name": name,
            "tests_run": result.testsRun,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "success_rate": (
                (result.testsRun - len(result.failures) - len(result.errors))
                / result.testsRun * 100
                if result.testsRun > 0
                else 0
            ),
        }

    def _print_summary(self):
        """Print test summary."""
        print("\n" + "=" * 70)
        print("TEST SUMMARY")
        print("=" * 70)
        print(f"Total Tests: {self.total_tests}")
        print(f"Passed: {self.total_passed}")
        print(f"Failed: {self.total_failed}")
        print(f"Errors: {self.total_errors}")
        print(
            f"Success Rate: {self.total_passed / self.total_tests * 100:.1f}%"
            if self.total_tests > 0
            else "0%"
        )
        print("=" * 70)

        print("\nPer-Test Results:")
        print("-" * 70)
        for name, result in self.results.items():
            status = (
                "PASS"
                if result["failed"] == 0 and result["errors"] == 0
                else "FAIL"
            )
            print(
                f"{name:30s} | {result['tests_run']:3d} tests | "
                f"{result['success_rate']:5.1f}% | {status}"
            )

    def generate_report(self, output_file="eval_reports/test_report.json"):
        """Generate JSON report."""
        import os

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        report = {
            "timestamp": datetime.now().isoformat(),
            "total_tests": self.total_tests,
            "passed": self.total_passed,
            "failed": self.total_failed,
            "errors": self.total_errors,
            "success_rate": (
                round(self.total_passed / self.total_tests * 100, 2)
                if self.total_tests > 0
                else 0
            ),
            "results": self.results,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\nReport saved to: {output_file}")
        return report


def main():
    parser = argparse.ArgumentParser(description="ButcherAI Test Runner")
    parser.add_argument(
        "--test", type=str, help="Run specific test module"
    )
    parser.add_argument(
        "--report", action="store_true", help="Generate JSON report"
    )
    parser.add_argument(
        "--report-file",
        type=str,
        default="eval_reports/test_report.json",
        help="Report output file",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Verbose output"
    )

    args = parser.parse_args()

    runner = TestRunner(verbose=args.verbose)

    if args.test:
        # Run specific test
        test_map = {
            "database": TestDatabase,
            "rag": TestRAGEngine,
            "agent": TestAgent,
            "multi_agent": TestMultiAgent,
            "ocr": TestOCR,
            "api": TestGeminiAPI,
            "ui": TestUI,
        }

        if args.test not in test_map:
            print(f"Unknown test: {args.test}")
            print(f"Available tests: {', '.join(test_map.keys())}")
            return 1

        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        suite.addTests(loader.loadTestsFromTestCase(test_map[args.test]))

        runner_result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
        result = runner_result.run(suite)

        print(f"\nResults for {args.test}:")
        print(f"  Tests Run: {result.testsRun}")
        print(f"  Failures: {len(result.failures)}")
        print(f"  Errors: {len(result.errors)}")

        if args.report:
            # Convert to runner result format for report
            runner.results[args.test] = {
                "name": args.test,
                "tests_run": result.testsRun,
                "failures": len(result.failures),
                "errors": len(result.errors),
                "success_rate": (
                    (result.testsRun - len(result.failures) - len(result.errors))
                    / result.testsRun * 100
                    if result.testsRun > 0
                    else 0
                ),
            }
            runner.total_tests = result.testsRun
            runner.total_passed = result.testsRun - len(result.failures) - len(result.errors)
            runner.total_failed = len(result.failures)
            runner.total_errors = len(result.errors)
            runner.generate_report(args.report_file)
    else:
        result = runner.run_all_tests()
        if args.report:
            runner.generate_report(args.report_file)

    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())