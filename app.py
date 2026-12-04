"""
ButcherAI v9.1 - Enhanced & Secured Streamlit Dashboard
=======================================================
Professional Arabic Business Intelligence Dashboard for Butcher Shops
"""

import streamlit as st
import os
import sqlite3
from datetime import date, datetime
from typing import Dict, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# ENV ─────────────────────────────────────────────────────────────────────────────
DB_PATH = os.environ.get("DB_PATH", "butcherai.db")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ── Operations Research ──────────────────────────────────────────────────────
try:
    from operations_research import (
        calculate_eoq,
        calculate_newsvendor,
        calculate_safety_stock,
        calculate_queue_mm1,
        solve_procurement_optimization,
        calculate_breakeven,
        quick_eoq,
        quick_newsvendor,
    )
    OPERATIONS_RESEARCH_AVAILABLE = True
except ImportError:
    OPERATIONS_RESEARCH_AVAILABLE = False

# ── Diagnostics ──────────────────────────────────────────────────────────────
try:
    import diagnose_hygiene as diag
    DIAG_AVAILABLE = True
except ImportError:
    DIAG_AVAILABLE = False

# ── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ButcherAI - ذكاء المحلات",
    page_icon="🥩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── DATABASE INITIALIZATION ─────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT DEFAULT '',
            hashed_pw TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            active INTEGER DEFAULT 1,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS login_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            attempt_time TEXT NOT NULL,
            success INTEGER NOT NULL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name_ar TEXT,
            name_en TEXT,
            category TEXT,
            reorder_point REAL,
            avg_price REAL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER,
            product_name_ar TEXT,
            sale_date TEXT,
            weight_kg REAL,
            unit_price REAL,
            total_price REAL,
            entered_by TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS inventory (
            product_id INTEGER PRIMARY KEY,
            current_stock_kg REAL,
            last_updated TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expense_date TEXT,
            category TEXT,
            amount_egp REAL,
            description TEXT,
            entered_by TEXT,
            is_live INTEGER DEFAULT 1
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS suppliers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name_ar TEXT NOT NULL,
            name_en TEXT,
            phone TEXT,
            area TEXT,
            payment_terms TEXT,
            notes TEXT,
            active INTEGER DEFAULT 1
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            username TEXT,
            action TEXT NOT NULL,
            table_name TEXT,
            record_id INTEGER,
            summary TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS llm_calls_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            feature TEXT NOT NULL,
            model TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            elapsed_sec REAL,
            estimated_cost_usd REAL,
            success INTEGER NOT NULL,
            error_message TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── AUTH ────────────────────────────────────────────────────────────────────
def _hash(pw: str) -> str:
    import hashlib
    import secrets
    salt = secrets.token_bytes(32)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 260000)
    return salt.hex() + ":" + dk.hex()

def _verify(pw: str, stored: str) -> bool:
    import hashlib
    salt_hex, dk_hex = stored.split(":")
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 260000)
    return dk.hex() == dk_hex

def _init_admin():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM users WHERE username='admin'")
    if c.fetchone()[0] == 0:
        admin_pw = _hash("admin123")
        c.execute(
            "INSERT INTO users (username, full_name, hashed_pw, role, active, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("admin", "System Administrator", admin_pw, "admin", 1, str(datetime.now())),
        )
        conn.commit()
    conn.close()

_init_admin()

# ── LOGIN PAGE ──────────────────────────────────────────────────────────────
def login_page():
    st.title("🥩 ButcherAI")
    st.markdown("نظام الذكاء الاصطناعي لمحلات اللحوم")
    st.divider()
    with st.form("login"):
        u = st.text_input("اسم المستخدم")
        p = st.text_input("كلمة المرور", type="password")
        if st.form_submit_button("تسجيل الدخول"):
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            row = c.execute("SELECT hashed_pw, active FROM users WHERE username=?", (u.strip(),)).fetchone()
            conn.close()
            if row and row[1] and _verify(p, row[0]):
                st.session_state["auth"] = True
                st.session_state["user"] = u.strip()
                st.session_state["role"] = "admin"
                st.rerun()
            else:
                st.error("اسم المستخدم أو كلمة المرور غير صحيحة")

def main_app():
    st.sidebar.title("🥩 ButcherAI")
    st.sidebar.write(f"مرحباً، {st.session_state.get('user', '')}")
    st.sidebar.divider()

    page = st.sidebar.radio("القائمة", [
        "🏠 الرئيسية",
        "📚 قاعدة المعرفة (RAG)",
        "🤖 الوكيل الذكي",
        "📓 استيراد من الدفتر الورقي",
        "💹 توقع الأسعار",
        "📊 لوحة المراقبة",
        "⚙️ محرك الأتمتة",
        "📈 بحوث العمليات",
        "🩺 تشخيص النظام",
        "🚚 إدارة الموردين",
        "📊 مراقبة الذكاء الاصطناعي",
        "🧪 تقييم الجودة",
        "💾 النسخ الاحتياطي",
        "📜 سجل التدقيق",
        "👥 إدارة المستخدمين",
        "⚙️ إدارة البيانات",
    ])

    if page == "🏠 الرئيسية":
        st.title("🏠 لوحة المعلومات الرئيسية")
        st.info("مرحباً بك في نظام ButcherAI الذكي لمحلات اللحوم.")
        col1, col2, col3 = st.columns(3)
        with col1:
            c1 = st.metric("حالة النظام", "متصل ✅")
        with col2:
            c2 = st.metric("النموذج", "Gemini Flash")
        with col3:
            c3 = st.metric("اللغة", "العربية")

    elif page == "📚 قاعدة المعرفة (RAG)":
        st.title("📚 قاعدة المعرفة (RAG)")
        st.info("نظام استرجاع معرفية ذكي للأسئلة المتعلقة بمحل اللحوم.")
        q = st.text_input("اسأل سؤالاً:")
        if q:
            st.info(f"سؤالك: {q}")
            st.info("إجابة: سيتم إضافة وظيفة الإجابة الذكية قريباً.")

    elif page == "🤖 الوكيل الذكي":
        st.title("🤖 الوكيل الذكي المستقل")
        st.info("وكيل ذكي يساعد في إدارة المحلات.")
        q = st.text_input("اسأل الوكيل:")
        if q:
            st.info(f"سؤالك: {q}")
            st.info("سيتم تنفيذ الأمر عبر الوكيل الذكي قريباً.")

    elif page == "📓 استيراد من الدفتر الورقي — Gemini Vision":
        st.title("📓 استيراد من الدفتر الورقي")
        st.markdown("رفع صورة لدفتر الحسابات واستخراج النص تلقائياً.")
        uploaded = st.file_uploader("اختر صورة", type=["jpg", "jpeg", "png"])
        if uploaded:
            st.image(uploaded, caption="الصورة المرفوعة")
            if st.button("قراءة الصورة"):
                st.info("جاري القراءة...")
                st.info("الوظيفة ستتوفر مع مفتاح Gemini API.")

    elif page == "💹 توقع الأسعار":
        st.title("💹 توقع الأسعار")
        st.info("نظام تنبؤ بأسعار اللحوم باستخدام LightGBM.")
        p = st.selectbox("اختر المنتج:", ["لحم بلدي", "مفروم", "فيليه", "كباب حلة"])
        if st.button("توقع السعر"):
            st.info(f"السعر المتوقع لـ {p}: سيتم حسابه بناءً على البيانات التاريخية.")

    elif page == "📊 لوحة المراقبة":
        st.title("📊 لوحة المراقبة")
        st.info("مراقبة أداء النظام واستخدام الذكاء الاصطناعي.")
        c1, col2, col3 = st.columns(3)
        c1.metric("طلبات LLM", "0")
        c2.metric("معدل النجاح", "0%")
        c3.metric("المدة المتوسطة", "0s")

    elif page == "⚙️ محرك الأتمتة":
        st.title("⚙️ محرك الأتمتة")
        st.info("نظام أتمتة المهام التلقائية.")
        if st.button("تشغيل المهام التلقائية"):
            st.info("جاري تشغيل المهام التلقائية...")

    elif page == "📈 بحوث العمليات":
        st.title("📈 بحوث العمليات - نظام الدعم واتخاذ القرار")
        st.info("نظام دعم القرارات لتحليل المخزون والتسعير.")

        or_tab = st.selectbox(
            "اختر الأداة:",
            ["التحليل الهجين (EOQ)", "نموذج الجريدة (Newsvendor)", "المخزون الاحتياطي", "نظرية الطوابير (M/M/1)", "التحسين الخطي (Linear Programming)", "نقطة التعادل (Break-even)"]
        )

        if or_tab == "التحليل الهجين (EOQ)":
            st.subheader("التحليل الهجين - كمية الطلب الاقتصادية")
            c1, c2 = st.columns(2)
            with col1:
                annual_demand = st.number_input("الطلب السنوي (وحدة)", min_value=1.0, value=1000.0)
                ordering_cost = st.number_input("تكلفة الطلب (جنيه)", min_value=0.0, value=50.0)
            with col2:
                holding_cost = st.number_input("تكلفة الاحتفاظ (جنيه/وحدة/سنة)", min_value=0.0, value=10.0)
                lead_time = st.number_input("مدة التوريد (أيام)", min_value=1, value=7)
            daily_std = st.number_input("انحراف المعياري للطلب اليومي", min_value=0.0, value=5.0)
            service_level = st.selectbox("مستوى الخدمة", [0.90, 0.95, 0.99], index=1)

            if st.button("حساب الكمية الاقتصادية"):
                from operations_research import calculate_eoq
                result = calculate_eoq(annual_demand, ordering_cost, holding_cost, lead_time, daily_std, service_level)
                st.metric("الكمية الاقتصادية", f"{result.eoq} وحدة")
                st.metric("عدد الطلبات سنوياً", f"{result.num_orders}")
                st.metric("التكلفة السنوية الإجمالية", f"{result.total_annual_cost:.2f} جنيه")
                st.metric("نقاط إعادة الطلب", f"{result.reorder_point} وحدة")

            elif or_tab == "نموذج الجريدة (Newsvendor)":
                st.subheader("نموذج الجريدة - المنتجات القابلة للتلف")
                col1, col2, col3 = st.columns(3)
                with col1:
                    mean_demand = st.number_input("المتوسط اليومي للطلب", min_value=0.0, value=100.0)
                    std_demand = st.number_input("الانحراف المعياري للطلب", min_value=0.0, value=20.0)
                with col2:
                    unit_cost = st.number_input("سعر الشراء للوحدة (جنيه)", min_value=0.0, value=50.0)
                    selling_price = st.number_input("سعر البيع للوحدة (جنيه)", min_value=0.0, value=100.0)
                with col3:
                    salvage_value = st.number_input("سعر الإنقاذ للوحدة (جنيه)", min_value=0.0, value=20.0)

                if st.button("حساب الكمية المثلى"):
                    result = calculate_newsvendor(mean_demand, std_demand, unit_cost, selling_price, salvage_value)
                    st.metric("الكمية المثلى", f"{result.optimal_quantity} وحدة")
                    st.metric("الربح المتوقع", f"{result.expected_profit:.2f} جنيه")
                    st.metric("مستوى الخدمة", f"{result.service_level:.2%}")

            elif or_tab == "المخزون الاحتياطي (Safety Stock)":
                st.subheader("حساب المخزون الاحتياطي")
                col1, col2 = st.columns(2)
                with col1:
                    daily_mean = st.number_input("المتوسط اليومي للطلب", min_value=0.0, value=50.0)
                    daily_std = st.number_input("الانحراف المعياري اليومي", min_value=0.0, value=10.0)
                with col2:
                    lead_mean = st.number_input("متوسط مدة التوريد (أيام)", min_value=1.0, value=5.0)
                    lead_std = st.number_input("الانحراف المعياري لمدة التوريد", min_value=0.0, value=1.0)
                with col3:
                    svc_level = st.selectbox("مستوى الخدمة", [0.90, 0.95, 0.99], index=1)

                if st.button("حساب المخزون الاحتياطي"):
                    result = calculate_safety_stock(daily_mean, daily_std, lead_mean, lead_std, svc_level)
                    st.metric("المخزون الاحتياطي", f"{result['safety_stock']} وحدة")
                    st.metric("نقاط إعادة الطلب", f"{result['reorder_point']} وحدة")

            elif or_tab == "نظرية الطوابير (M/M/1)":
                st.subheader("نظرية الطابور - النظام M/M/1")
                col1, col2 = st.columns(2)
                with col1:
                    arrival_rate = st.number_input("معدل الوصول (عميل/ساعة)", min_value=0.1, value=10.0)
                with col2:
                    service_rate = st.number_input("معدل الخدمة (عميل/ساعة)", min_value=0.1, value=15.0)

                if st.button("حساب نظرية الطابور"):
                    result = calculate_queue_mm1(arrival_rate, service_rate)
                    st.metric("معدل الاستخدام", f"{result.utilization:.2%}")
                    st.metric("متوسط العملاء في النظام", f"{result.avg_customers_in_system}")
                    st.metric("متوسط الوقت في النظام", f"{result.avg_time_in_system:.2f} ساعة")
                    st.metric("متوسط وقت الانتظار", f"{result.avg_time_in_queue:.2f} ساعة")

            elif or_tab == "التحسين الخطي (Linear Programming)":
                st.subheader("تحسين الشراء باستخدام البرمجة الخطية")
                st.info("حدد المنتجات والميزانية وسعة التخزين لحساب الكميات المثلى للشراء.")
                st.info("هذه الميزة تتطلب إعداد المنتجات والأسعار في قاعدة البيانات أولاً.")

            elif or_tab == "نقطة التعادل (Break-even)":
                st.subheader("تحليل نقطة التعادل")
                col1, col2, col3 = st.columns(3)
                with col1:
                    fixed_costs = st.number_input("التكاليف الثابتة (جنيه)", min_value=0.0, value=5000.0)
                with col2:
                    price_per_unit = st.number_input("سعر البيع للوحدة (جنيه)", min_value=0.0, value=50.0)
                with col3:
                    variable_cost = st.number_input("تكلفة الوحدة المتغيرة (جنيه)", min_value=0.0, value=30.0)

                if st.button("حساب نقطة التعادل"):
                    result = calculate_breakeven(fixed_costs, price_per_unit, variable_cost)
                    st.metric("نقطة التعادل (كمية)", f"{result['break_even_quantity']} وحدة")
                    st.metric("نقطة التعادل (إيرادات)", f"{result['break_even_revenue']:.0f} جنيه")
                    st.metric("هامش المساهمة", f"{result['contribution_margin']:.2f} جنيه/وحدة")

    elif page == "🩺 تشخيص النظام":
        st.title("🩺 تشخيص النظام")
        st.markdown("يختبر النظام للكشف عن المشاكل المحتملة قبل أن تصبح مشاكل.")

        if not DIAG_AVAILABLE:
            st.error("❌ وحدة التشخيص الذاتي غير متاحة. تأكد من وجود diagnose_hygiene.py")
        else:
            st.subheader("تشخيص النظام")
            col1, col2, col3 = st.columns(3)

            if st.button("تشغيل التشخيص الكامل", type="primary"):
                with st.spinner("جاري تشغيل التشخيص..."):
                    try:
                        diag_result = diag.run_full_diagnose(db_path=DB_PATH)

                        # Orphan sales
                        orphan = diag_result.get("orphan_sales", {})
                        st.subheader("1) بيانات المبيعات غير المرتبطة")
                        st.write(f"إجمالي المعاملات: {orphan.get('total_sales', 0)}")
                        st.write(f"عناصر مخزنة (يتيمة): {orphan.get('orphan_rows', 0)}")
                        st.write(f"صفقات بدون منتج مطابق: {orphan.get('null_product_id_rows', 0)}")

                        if orphan.get("orphans"):
                            st.subheader("عناصر مخزنة غير موجودة في المنتجات:")
                            for r in orphan["orphans"][:10]:
                                st.write(f"  معرّف المستند: {r[0]}، عدد الصفوف: {r[1]}، أول تاريخ: {r[2]}")

                        if orphan.get("orphan_names"):
                            st.write("أسماء المنتجات على هذه الصفحات (المعرف، الاسم، العدد):")
                            for r in orphan["orphan_names"][:10]:
                                st.write(f"  {r}")

                        # Backups
                        st.subheader("2) النسخ الاحتياطية والمهمة المجدولة")
                        backups = orphan.get("backups", {})
                        if backups.get("backups"):
                            st.write("النسخ الاحتياطية (أحدث 6):")
                            for when, name in backups["backups"]:
                                st.write(f"  {when.strftime('%Y-%m-%d %H:%M')}  {name}")
                        if backups.get("newest_age_days") is not None:
                            st.info(f"النسخة الاحتياطية الأحدث عمرها: {backups['newest_age_days']} أيام")

                        if backups.get("task_info"):
                            st.write("معلومات المهمة المجدولة:")
                            for k, v in backups["task_info"].items():
                                st.write(f"  {k}: {v}")

                        # Admin
                        st.subheader("3) مسؤول النظام")
                        admins = orphan.get("admin", {})
                        if admins.get("users"):
                            for u in admins["users"]:
                                st.write(f"  {u}")
                        else:
                            st.info("لا يوجد مستندون مسجلون.")

                    except Exception as exc:
                        st.error(f"❌ خطأ في التشخيص: {exc}")

    else:
        st.error(f"الصفحة غير معروفة: {page}")

# ── RUN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main_app()