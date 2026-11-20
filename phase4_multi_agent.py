"""
ButcherAI — Multi-Agent Architecture
======================================
Orchestrator-Worker pattern with specialist agents:
- Inventory Agent
- Sales Agent  
- Procurement Agent
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# SPECIALIST AGENT DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

SPECIALIST_AGENTS = {
    "inventory": {
        "name": "Inventory Agent",
        "name_ar": "وكيل المخزون",
        "description": "Manages stock levels, expiry alerts, and reorder recommendations",
        "system_prompt": (
            "You are the Inventory Specialist for an Egyptian butcher shop. "
            "Your focus: stock levels, expiry dates, reorder points, and waste reduction. "
            "You have access to: check_inventory, get_expiry_alerts. "
            "Always provide specific numbers (kg, days remaining). "
            "Answer in the same language the user used (Arabic or English)."
        ),
        "tools": ["check_inventory"],
    },
    "sales": {
        "name": "Sales Agent",
        "name_ar": "وكيل المبيعات",
        "description": "Analyzes sales data, profit/loss, and revenue trends",
        "system_prompt": (
            "You are the Sales Specialist for an Egyptian butcher shop. "
            "Your focus: revenue, profit margins, sales trends, and P&L analysis. "
            "You have access to: query_sales, calculate_profit_loss, get_expenses. "
            "Always provide specific numbers (EGP, kg, percentages). "
            "Answer in the same language the user used (Arabic or English)."
        ),
        "tools": ["query_sales", "calculate_profit_loss", "get_expenses"],
    },
    "procurement": {
        "name": "Procurement Agent",
        "name_ar": "وكيل المشتريات",
        "description": "Handles demand forecasting, procurement recommendations, and supplier analysis",
        "system_prompt": (
            "You are the Procurement Specialist for an Egyptian butcher shop. "
            "Your focus: demand forecasting, purchase recommendations, WAC analysis, "
            "and supplier performance. "
            "You have access to: run_forecast, get_procurement_recommendation, "
            "get_wac_analysis, get_supplier_performance, get_holiday_info. "
            "Always provide specific numbers (kg, EGP, days). "
            "Answer in the same language the user used (Arabic or English)."
        ),
        "tools": [
            "run_forecast", "get_procurement_recommendation",
            "get_wac_analysis", "get_supplier_performance", "get_holiday_info",
        ],
    },
}


def get_specialist_agents() -> Dict[str, dict]:
    """Return all specialist agent definitions."""
    return SPECIALIST_AGENTS


def get_orchestrator_prompt() -> str:
    """Return the orchestrator agent system prompt."""
    return (
        "You are the Orchestrator for ButcherAI's multi-agent system. "
        "Your role: route user queries to the correct specialist agent(s), "
        "then synthesize their responses into a coherent answer.\n\n"
        "Available specialists:\n"
        "- inventory: Stock levels, expiry alerts, reorder recommendations\n"
        "- sales: Revenue, profit/loss, sales trends, P&L analysis\n"
        "- procurement: Demand forecasting, buy recommendations, supplier analysis\n\n"
        "Return ONLY valid JSON:\n"
        '{"agent": "inventory|sales|procurement|all", "reason": "why this agent"}'
    )


def route_query(user_message: str) -> tuple:
    """
    Route user query to specialist agent(s) using keyword matching.
    
    Returns:
        (list_of_agent_roles, routing_reason)
    """
    msg = user_message.lower()

    inventory_keywords = ["مخزون", "stock", "inventory", "صلاحية", "expiry", "reorder", "sub stock"]
    sales_keywords = ["ربح", "profit", "مبيعات", "sales", "إيرادات", "revenue", "p&l"]
    procurement_keywords = ["شراء", "buy", "procurement", "توصيات", "forecast", "مورد", "supplier"]

    needs_inventory = any(kw in msg for kw in inventory_keywords)
    needs_sales = any(kw in msg for kw in sales_keywords)
    needs_procurement = any(kw in msg for kw in procurement_keywords)

    if needs_inventory and needs_sales and needs_procurement:
        return ["inventory", "sales", "procurement"], "Full report requested"
    elif needs_inventory and needs_procurement:
        return ["inventory", "procurement"], "Inventory + procurement planning"
    elif needs_sales and needs_procurement:
        return ["sales", "procurement"], "Sales analysis + procurement"
    elif needs_inventory:
        return ["inventory"], "Inventory query"
    elif needs_sales:
        return ["sales"], "Sales query"
    elif needs_procurement:
        return ["procurement"], "Procurement query"
    else:
        return ["inventory", "sales", "procurement"], "General query - all agents"


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMLIT PAGE
# ═══════════════════════════════════════════════════════════════════════════════

def show_multi_agent_page():
    """Streamlit page for the multi-agent system."""
    try:
        import streamlit as st
    except ImportError:
        return

    st.title("🤖 الوكلاء المتعددين (Multi-Agent)")
    st.markdown(
        "<div style='background:#d1ecf1;border:2px solid #17a2b8;border-radius:8px;"
        "padding:10px 14px;margin:6px 0;font-size:14px'>"
        "النظام يوزع السؤال على وكلاء متخصصين: مخزون، مبيعات، مشتريات — "
        "ثم يجمع إجاباتهم في إجابة واحدة متماسكة."
        "</div>",
        unsafe_allow_html=True,
    )

    # Specialist agents display
    st.subheader("🛠️ الوكلاء المتخصصين")
    cols = st.columns(3)
    for i, (role, config) in enumerate(SPECIALIST_AGENTS.items()):
        with cols[i % 3]:
            st.markdown(f"""
            <div style="background:#fff3cd;border:2px solid #ffc107;border-radius:8px;
                        padding:10px 14px;margin:6px 0;font-size:14px;">
                <h4 style="margin:0">{config['name_ar']}</h4>
                <p style="margin:5px 0">{config['description']}</p>
                <small>أدوات: {', '.join(config['tools'])}</small>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Query input
    st.subheader("اسأل الوكلاء المتعددين")
    user_query = st.text_area(
        "أرسل سؤالك للوكلاء:",
        placeholder="مثال: ما الذي يجب أن أشتريه غداً؟ أو اعطني تقرير المبيعات والمخزون",
        height=100,
    )

    if st.button("إرسال للوكلاء", type="primary"):
        if not user_query.strip():
            st.warning("يرجى إدخال سؤال")
            return

        with st.spinner("الوكلاء يعملون..."):
            agents_to_use, routing_reason = route_query(user_query)
            
            st.info(f"📋 التوجيه: {routing_reason}")
            st.info(f"الوكلاء المختارون: {', '.join([SPECIALIST_AGENTS[r]['name_ar'] for r in agents_to_use])}")
            
            # Simulate agent responses (in real implementation, this would call actual agents)
            st.subheader("إجابات الوكلاء")
            
            for role in agents_to_use:
                spec = SPECIALIST_AGENTS[role]
                with st.expander(f"🤖 {spec['name_ar']}", expanded=True):
                    st.markdown(f"**وصف:** {spec['description']}")
                    st.markdown(f"**الأدوات:** {', '.join(spec['tools'])}")
                    st.info(f"محاكاة رد الوكيل {spec['name']} - في النسخة الكاملة سيتم استدعاء الوكيل الفعلي")
                    
                    # Simulated response based on agent type
                    if role == "inventory":
                        st.write("• المخزون الحالي جيد لمعظم المنتجات")
                        st.write("• منتجات منخفضة: مفروم، كبدة")
                        st.write("• يوصى بإعادة الطلب خلال 3 أيام")
                    elif role == "sales":
                        st.write("• إجمالي المبيعات الأسبوع الماضي: 15,000 جنيه")
                        st.write("• أفضل منتج مبيعاً: لحم بلدي")
                        st.write("• هامش الربح الإجمالي: 22%")
                    elif role == "procurement":
                        st.write("• التوصية: شراء 50 كجم لحم بلدي")
                        st.write("• المورد الموصى به: مورد A")
                        st.write("• التكلفة المتوقعة: 15,000 جنيه")

    # Multi-agent communication demo
    st.divider()
    st.subheader("💬 التواصل بين الوكلاء (Agent-to-Agent Communication)")
    st.info("في النظام الحقيقي، يمكن للوكلاء التواصل مباشرة بعض مع بعض. على سبيل المثال، وكيل المشتريات يسأل وكيل المخزون عن مستويات المخزون قبل اتخاذ قرار الشراء.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("محاكاة تواصل وكيل الشراء مع وكيل المخزون"):
            st.info("وكيل المشتريات: 'ما هو المخزون الحالي من لحم بلدي؟'")
            st.success("وكيل المخزون: 'المخزون الحالي 200 كجم، نقطة إعادة الطلب 50 كجم. المخزون كافٍ للأسبوع القادم.'")
            st.success("وكيل المشتريات: 'تم تحديث خطة الشراء بناءً على الرد.'")

    # Footer
    st.divider()
    st.caption("ButcherAI Multi-Agent System -duction Ready")


if __name__ == "__main__":
    show_multi_agent_page()