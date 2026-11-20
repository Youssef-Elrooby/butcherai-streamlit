"""
ButcherAI — Operations Research & Agentic AI Engine
====================================================
Operations Research models for butcher shop optimization:
- EOQ (Economic Order Quantity)
- Newsvendor Model (perishable goods)
- Safety Stock Calculation
- Queueing Theory (M/M/1)
- Linear Programming (Procurement Optimization)
- Break-even Analysis
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats, optimize


# ─────────────────────────────────────────────────────────────────────────────
# 1. EOQ (Economic Order Quantity)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EOQResult:
    eoq: float                      # Economic Order Quantity (units)
    num_orders: float               # Number of orders per year
    time_between_orders: float      # Days between orders
    total_annual_cost: float        # Total annual inventory cost
    ordering_cost: float            # Annual ordering cost
    holding_cost: float             # Annual holding cost
    reorder_point: float            # Reorder point (units)


def calculate_eoq(
    annual_demand: float,
    ordering_cost: float,
    holding_cost_per_unit: float,
    lead_time_days: int = 7,
    daily_demand_std: float = 0.0,
    service_level: float = 0.95,
) -> EOQResult:
    """
    Economic Order Quantity (EOQ) Model.
    
    Finds the optimal order quantity that minimizes total inventory cost
    (ordering cost + holding cost).
    
    Parameters:
        annual_demand: Annual demand in units
        ordering_cost: Cost per order (fixed cost per order placed)
        holding_cost_per_unit: Holding cost per unit per year
        lead_time_days: Lead time in days for delivery
        daily_demand_std: Standard deviation of daily demand
        service_level: Desired service level (0.95 = 95%)
    
    Returns:
        EOQResult with optimal order quantity and related metrics
    """
    if annual_demand <= 0 or ordering_cost <= 0 or holding_cost_per_unit <= 0:
        return EOQResult(
            eoq=0.0,
            num_orders=0.0,
            time_between_orders=0.0,
            total_annual_cost=0.0,
            ordering_cost=0.0,
            holding_cost=0.0,
            reorder_point=0.0,
        )

    # EOQ formula: Q* = sqrt(2DS/H)
    eoq = math.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)

    # Number of orders per year
    num_orders = annual_demand / eoq

    # Time between orders (days)
    time_between_orders = 365 / num_orders if num_orders > 0 else 0

    # Costs
    ordering_cost_annual = (annual_demand / eoq) * ordering_cost
    holding_cost_annual = (eoq / 2) * holding_cost_per_unit
    total_annual_cost = ordering_cost_annual + holding_cost_annual

    # Reorder point with safety stock
    daily_demand = annual_demand / 365
    reorder_point = daily_demand * lead_time_days

    if daily_demand_std > 0:
        z = stats.norm.ppf(service_level)
        safety_stock = z * daily_demand_std * math.sqrt(lead_time_days)
        reorder_point += safety_stock

    return EOQResult(
        eoq=round(eoq, 2),
        num_orders=round(num_orders, 2),
        time_between_orders=round(time_between_orders, 2),
        total_annual_cost=round(total_annual_cost, 2),
        ordering_cost=round(ordering_cost_annual, 2),
        holding_cost=round(holding_cost_annual, 2),
        reorder_point=round(reorder_point, 2),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 2. NEWSVENDOR MODEL (Perishable Goods - Perfect for Meat!)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class NewsvendorResult:
    optimal_quantity: float       # Optimal order quantity
    critical_ratio: float         # Critical ratio (Cu / (Cu + Co))
    expected_profit: float        # Expected profit at optimal quantity
    expected_sales: float         # Expected sales
    expected_leftover: float      # Expected unsold inventory
    expected_shortage: float      # Expected unmet demand
    service_level: float          # Achieved service level


def calculate_newsvendor(
    mean_demand: float,
    std_demand: float,
    unit_cost: float,
    selling_price: float,
    salvage_value: float = 0.0,
) -> NewsvendorResult:
    """
    Newsvendor Model for perishable goods (perfect for fresh meat!).
    
    Finds the optimal order quantity that maximizes expected profit
    given uncertain demand.
    
    Parameters:
        mean_demand: Mean daily demand
        std_demand: Standard deviation of daily demand
        unit_cost: Cost to purchase one unit
        selling_price: Selling price per unit
        salvage_value: Salvage value per unsold unit (default 0)
    
    Returns:
        NewsvendorResult with optimal quantity and metrics
    """
    if mean_demand <= 0 or std_demand <= 0 or unit_cost <= 0 or selling_price <= 0:
        return NewsvendorResult(
            optimal_quantity=0.0,
            critical_ratio=0.0,
            expected_profit=0.0,
            expected_sales=0.0,
            expected_leftover=0.0,
            expected_shortage=0.0,
            service_level=0.0,
        )

    # Critical ratio: Cu / (Cu + Co)
    cu = selling_price - unit_cost  # Underage cost
    co = unit_cost - salvage_value  # Overage cost
    critical_ratio = cu / (cu + co)

    # Optimal quantity: Q* = mean + z * std
    z = stats.norm.ppf(critical_ratio)
    optimal_quantity = max(0, mean_demand + z * std_demand)

    # Expected sales, leftover, shortage
    expected_sales = mean_demand * stats.norm.cdf(
        (optimal_quantity - mean_demand) / std_demand
    ) + std_demand * stats.norm.pdf((optimal_quantity - mean_demand) / std_demand)
    expected_leftover = max(0, optimal_quantity - expected_sales)
    expected_shortage = max(0, mean_demand - expected_sales)

    # Expected profit
    expected_profit = (
        selling_price * expected_sales
        - unit_cost * optimal_quantity
        + salvage_value * expected_leftover
    )
    service_level = stats.norm.cdf((optimal_quantity - mean_demand) / std_demand)

    return NewsvendorResult(
        optimal_quantity=round(optimal_quantity, 2),
        critical_ratio=round(critical_ratio, 4),
        expected_profit=round(expected_profit, 2),
        expected_sales=round(expected_sales, 2),
        expected_leftover=round(expected_leftover, 2),
        expected_shortage=round(expected_shortage, 2),
        service_level=round(service_level, 4),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. SAFETY STOCK CALCULATION
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_safety_stock(
    daily_demand_mean: float,
    daily_demand_std: float,
    lead_time_mean: float,
    lead_time_std: float,
    service_level: float = 0.95,
) -> dict:
    """
    Calculate safety stock considering demand AND lead time variability.
    
    Parameters:
        daily_demand_mean: Average daily demand
        daily_demand_std: Std dev of daily demand
        lead_time_mean: Average lead time in days
        lead_time_std: Std dev of lead time in days
        service_level: Desired service level (0.95 = 95%)
    
    Returns:
        dict with safety_stock, reorder_point, service_level, z_score,
        sigma_demand_lead_time
    """
    z = stats.norm.ppf(service_level)

    # Combined std dev of demand during lead time
    sigma_dlt = math.sqrt(
        (lead_time_mean * daily_demand_std ** 2)
        + (daily_demand_mean ** 2 * lead_time_std ** 2)
    )

    safety_stock = z * sigma_dlt
    reorder_point = daily_demand_mean * lead_time_mean + safety_stock

    return {
        "safety_stock": round(safety_stock, 2),
        "reorder_point": round(reorder_point, 2),
        "service_level": service_level,
        "z_score": round(z, 3),
        "sigma_demand_lead_time": round(sigma_dlt, 2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. QUEUEING THEORY (M/M/1 Queue)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class QueueingResult:
    arrival_rate: float           # λ (customers per hour)
    service_rate: float           # μ (customers per hour)
    utilization: float            # ρ = λ/μ
    avg_customers_in_system: float    # L
    avg_customers_in_queue: float     # Lq
    avg_time_in_system: float         # W (hours)
    avg_time_in_queue: float          # Wq (hours)
    probability_empty: float        # P0
    probability_wait: float         # Pw (probability customer waits)
    stability: bool                 # Is ρ < 1?


def calculate_queue_mm1(arrival_rate: float, service_rate: float) -> QueueingResult:
    """
    M/M/1 Queueing Model.
    
    Single server queue with Poisson arrivals and exponential service times.
    
    Parameters:
        arrival_rate: λ (customers arriving per hour)
        service_rate: μ (customers served per hour)
    
    Returns:
        QueueingResult with all queueing metrics
    """
    if arrival_rate <= 0 or service_rate <= 0:
        return QueueingResult(
            arrival_rate=arrival_rate,
            service_rate=service_rate,
            utilization=0.0,
            avg_customers_in_system=float("inf"),
            avg_customers_in_queue=float("inf"),
            avg_time_in_system=float("inf"),
            avg_time_in_queue=float("inf"),
            probability_empty=0.0,
            probability_wait=1.0,
            stability=False,
        )

    rho = arrival_rate / service_rate

    if rho >= 1:
        return QueueingResult(
            arrival_rate=arrival_rate,
            service_rate=service_rate,
            utilization=rho,
            avg_customers_in_system=float("inf"),
            avg_customers_in_queue=float("inf"),
            avg_time_in_system=float("inf"),
            avg_time_in_queue=float("inf"),
            probability_empty=0.0,
            probability_wait=1.0,
            stability=False,
        )

    # L = ρ / (1 - ρ)
    l = rho / (1 - rho)
    # Lq = ρ² / (1 - ρ)
    lq = (rho ** 2) / (1 - rho)
    # W = L / λ
    w = l / arrival_rate
    # Wq = Lq / λ
    wq = lq / arrival_rate
    # P0 = 1 - ρ
    p0 = 1 - rho
    # Pw = ρ
    pw = rho

    return QueueingResult(
        arrival_rate=round(arrival_rate, 2),
        service_rate=round(service_rate, 2),
        utilization=round(rho, 4),
        avg_customers_in_system=round(l, 2),
        avg_customers_in_queue=round(lq, 2),
        avg_time_in_system=round(w, 3),
        avg_time_in_queue=round(wq, 3),
        probability_empty=round(p0, 3),
        probability_wait=round(pw, 4),
        stability=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 5. LINEAR PROGRAMMING (Procurement Optimization)
# ═══════════════════════════════════════════════════════════════════════════════

def solve_procurement_optimization(
    products: list,
    budget: float,
    storage_capacity: float,
    min_demand: list = None,
) -> dict:
    """
    Linear Programming for procurement optimization.
    
    Maximize profit subject to budget and storage constraints.
    
    Parameters:
        products: List of dicts with keys:
            name, cost_per_unit, selling_price,
            storage_space_per_unit, max_demand
        budget: Total budget available
        storage_capacity: Total storage capacity (units of space)
        min_demand: Optional list of minimum quantities per product
    
    Returns:
        dict with optimal quantities, total profit, and status
    """
    try:
        from scipy.optimize import linprog
    except ImportError:
        return {"error": "scipy.optimize not available for linear programming"}

    n = len(products)

    # Objective: Maximize profit = -minimize(-profit)
    c = []
    for p in products:
        profit_per_unit = p["selling_price"] - p["cost_per_unit"]
        c.append(-profit_per_unit)  # Negative for minimization

    # Constraints:
    # 1. Budget: sum(cost_i * x_i) <= budget
    # 2. Storage: sum(storage_i * x_i) <= storage_capacity
    a_ub = [[p["cost_per_unit"] for p in products]]
    b_ub = [budget]

    a_ub.append([p["storage_space_per_unit"] for p in products])
    b_ub.append(storage_capacity)

    # Bounds: 0 <= x_i <= max_demand_i
    bounds = []
    for p in products:
        max_d = p.get("max_demand", None)
        bounds.append((0, max_d if max_d else None))

    result = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if result.success:
        quantities = result.x
        total_profit = -result.fun
        total_cost = sum(p["cost_per_unit"] * q for p, q in zip(products, quantities))
        total_storage = sum(
            p["storage_space_per_unit"] * q for p, q in zip(products, quantities)
        )

        return {
            "success": True,
            "quantities": [round(q, 2) for q in quantities],
            "total_profit": round(total_profit, 2),
            "total_cost": round(total_cost, 2),
            "total_storage": round(total_storage, 2),
            "products": [
                {
                    "name": p["name"],
                    "optimal_quantity": round(q, 2),
                    "profit_contribution": round(
                        (p["selling_price"] - p["cost_per_unit"]) * q, 2
                    ),
                }
                for p, q in zip(products, quantities)
            ],
        }
    else:
        return {"success": False, "error": "Optimization failed: " + result.message}


# ═══════════════════════════════════════════════════════════════════════════════
# 6. BREAK-EVEN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_breakeven(
    fixed_costs: float, price_per_unit: float, variable_cost_per_unit: float
):
    """
    Break-even analysis.
    
    Returns:
        dict with break-even quantity, revenue, and margin info
    """
    contribution_margin = price_per_unit - variable_cost_per_unit

    if contribution_margin <= 0:
        return {
            "break_even_quantity": float("inf"),
            "break_even_revenue": float("inf"),
            "contribution_margin": contribution_margin,
            "contribution_margin_ratio": 0,
            "message": "Price must be greater than variable cost",
        }

    beq = fixed_costs / contribution_margin
    berev = beq * price_per_unit
    cmr = contribution_margin / price_per_unit

    return {
        "break_even_quantity": round(beq, 2),
        "break_even_revenue": round(berev, 2),
        "contribution_margin": round(contribution_margin, 2),
        "contribution_margin_ratio": round(cmr, 4),
        "fixed_costs": fixed_costs,
        "price_per_unit": price_per_unit,
        "variable_cost_per_unit": variable_cost_per_unit,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def quick_eoq(
    daily_demand: float, ordering_cost: float, holding_cost: float
):
    """Quick EOQ from daily demand."""
    annual_demand = daily_demand * 365
    return calculate_eoq(annual_demand, ordering_cost, holding_cost)


def quick_newsvendor(
    mean_daily: float, std_daily: float, cost: float, price: float
):
    """Quick newsvendor calculation."""
    return calculate_newsvendor(mean_daily, std_daily, cost, price)