"""
ButcherAI - Database Tests
==========================
Tests for database initialization, CRUD operations, and data integrity.
"""

import sqlite3
import os
import sys
import unittest
from datetime import date, datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db_init import init_database


class TestDatabaseInit(unittest.TestCase):
    """Test database initialization functionality."""

    def setUp(self):
        """Set up test database."""
        self.test_db = "test_deploy.db"
        # Remove existing test database
        if os.path.exists(self.test_db):
            os.remove(self.test_db)

    def tearDown(self):
        """Clean up test database."""
        if os.path.exists(self.test_db):
            os.remove(self.test_db)

    def test_database_creation(self):
        """Test that database is created successfully."""
        result = init_database(self.test_db)
        self.assertTrue(result["success"])
        self.assertGreater(result["tables_created"], 0)

    def test_tables_created(self):
        """Test that all required tables are created."""
        result = init_database(self.test_db)
        self.assertTrue(result["success"])
        self.assertGreaterEqual(len(result["tables_created"]), 15)

        expected_tables = [
            "users",
            "login_attempts",
            "products",
            "sales",
            "inventory",
            "expenses",
            "suppliers",
            "audit_log",
            "llm_calls_log",
            "automation_log",
            "failure_queue",
            "automation_alerts",
        ]
        for table in expected_tables:
            self.assertIn(table, result["tables_created"])

    def test_admin_user_created(self):
        """Test that admin user is created during initialization."""
        result = init_database(self.test_db)
        self.assertTrue(result["admin_created"])

    def test_database_tables_structure(self):
        """Test that database tables have correct structure."""
        conn = sqlite3.connect(self.test_db)
        c = conn.cursor()

        # Check users table columns
        c.execute("PRAGMA table_info(users)")
        columns = c.fetchall()
        column_names = [col[1] for col in columns]
        expected_columns = ["id", "username", "full_name", "hashed_pw", "role", "active", "created_at"]
        for col in expected_columns:
            self.assertIn(col, column_names)

        # Check sales table columns
        c.execute("PRAGMA table_info(sales)")
        columns = c.fetchall()
        column_names = [col[1] for col in columns]
        expected_columns = ["id", "product_id", "product_name_ar", "sale_date",
                           "weight_kg", "unit_price", "total_price", "entered_by"]
        for col in expected_columns:
            self.assertIn(col, column_names)

        conn.close()


if __name__ == "__main__":
    unittest.main()