"""
ButcherAI Test Suite
====================
Comprehensive test suite for the ButcherAI v9.1 system.

Test Categories:
- Unit Tests: Individual component testing
- Integration Tests: Cross-module testing
- Integration Tests: Cross-module testing
- Performance Tests: Load and stress testing
- Security Tests: Security vulnerability testing
- Acceptance Tests: User acceptance testing

Test Categories:
- RAG Engine Tests
- Agent System Tests
- Multi-Agent Tests
- OCR Tests
- Forecasting Tests
- Automation Engine Tests
- Security Tests
- Performance Tests
"""

__version__ = "1.0.0"
__author__ = "ButcherAI Team"

# Test configuration
TEST_CONFIG = {
    "database": "test_butcherai.db",
    "api_key": "test_api_key_12345",
    "timeout": 30,
    "max_retries": 3,
    "retry_delay": 1,
}

# Test data
TEST_PRODUCTS = [
    {
        "name_ar": "لحم بلدي",
        "name_en": "Baladi Meat",
        "category": "Carcass",
        "reorder_point": 50.0,
        "avg_price": 300.0,
        "avg_cost": 250.0,
        "avg_margin": 16.0,
    },
    {
        "name_ar": "مفروم",
        "name_en": "Ground Meat",
        "category": "Ground",
        "reorder_point": 20.0,
        "avg_price": 120.0,
        "avg_cost": 100.0,
        "avg_margin": 20.0,
    },
    {
        "name_ar": "فيليه",
        "name_en": "Fillet",
        "category": "Premium",
        "reorder_point": 5.0,
        "avg_price": 460.0,
        "avg_cost": 360.0,
        "avg_margin": 21.0,
    },
    {
        "name_ar": "دوش",
        "name_en": "Chuck",
        "category": "Standard",
        "reorder_point": 10.0,
        "avg_price": 360.0,
        "avg_cost": 290.0,
        "avg_margin": 19.0,
    },
    {
        "name_ar": "ريش",
        "name_en": "Ribs",
        "category": "Standard",
        "reorder_point": 10.0,
        "avg_price": 380.0,
        "avg_cost": 300.0,
        "avg_margin": 21.0,
    },
]

TEST_SALES_DATA = [
    {
        "product_id": 1,
        "product_name_ar": "لحم بلدي",
        "sale_date": "2026-01-01",
        "weight_kg": 5.0,
        "unit_price": 300.0,
        "total_price": 1500.0,
        "entered_by": "admin",
    },
    {
        "product_id": 2,
        "product_name_ar": "مفروم",
        "sale_date": "2026-01-01",
        "weight_kg": 2.0,
        "unit_price": 120.0,
        "total_price": 240.0,
        "entered_by": "admin",
    },
    {
        "product_id": 3,
        "product_name_ar": "فيليه",
        "sale_date": "2026-01-01",
        "weight_kg": 1.0,
        "unit_price": 460.0,
        "total_price": 460.0,
        "entered_by": "admin",
    },
]

TEST_SUPPLIERS = [
    {
        "name_ar": "مورد أ",
        "name_en": "Supplier A",
        "phone": "01012345678",
        "area": "القاهرة",
        "payment_terms": "نقدي",
        "notes": "مورد جيد",
        "active": 1,
    },
    {
        "name_ar": "مورد ب",
        "name_en": "Supplier B",
        "phone": "01098765432",
        "area": "الجيزة",
        "payment_terms": "آجل 7 أيام",
        "notes": "مورد ممتاز",
        "active": 1,
    },
]

TEST_EXPENSES = [
    {
        "expense_date": "2026-01-01",
        "category": "كهرباء",
        "amount_egp": 500.0,
        "description": "فاتورة الكهرباء",
        "entered_by": "admin",
        "is_live": 1,
    },
    {
        "expense_date": "2026-01-02",
        "category": "إيجار",
        "amount_egp": 3000.0,
        "description": "إيجار المحل",
        "entered_by": "admin",
        "is_live": 1,
    },
]

TEST_INVENTORY = [
    {
        "product_id": 1,
        "current_stock_kg": 100.0,
        "last_updated": "2026-01-01",
    },
    {
        "product_id": 2,
        "current_stock_kg": 50.0,
        "last_updated": "2026-01-01",
    },
    {
        "product_id": 3,
        "current_stock_kg": 20.0,
        "last_updated": "2026-01-01",
    },
]
