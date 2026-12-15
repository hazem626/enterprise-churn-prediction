import pandas as pd
import requests
import streamlit as st
from config import (
    API_PREDICT_URL,
    BATCH_PRIORITY_PATH,
    SHAP_IMAGE_PATH,
    CALIBRATION_IMAGE_PATH
)

st.set_page_config(page_title="Customer Churn & Retention Analytics", layout="wide")

st.title("📊 Customer Churn Prediction & Retention Decision System")
st.markdown(
    "Prioritize active-base retention campaigns via batch financial risk scoring or simulate customer profiles via the FastAPI model-serving demo."
)

tab_batch, tab_sim = st.tabs([
    "🎯 Batch Retention Priority List (Primary Product)",
    "🧪 Single Customer Simulator (API Demo)"
])

# ==============================================================================
# Tab 1: Weekly Batch Retention Priority List
# ==============================================================================
with tab_batch:
    st.subheader("Active Customer Base Retention Priority List (Recency ≤ 180 Days)")
    st.caption(
        "Customers are ranked by Expected Revenue at Risk (Churn Probability × Trailing 12M Net Spend) with per-customer positive SHAP drivers (log-odds)."
    )

    if not BATCH_PRIORITY_PATH.exists():
        st.warning(
            "⚠️ `batch_retention_priority.csv` not found. Run the training & batch scoring script first."
        )
    else:
        batch_df = pd.read_csv(BATCH_PRIORITY_PATH)

        f1, f2, f3 = st.columns([1, 1, 1.2])
        with f1:
            selected_tiers = st.multiselect(
                "Filter by Risk Tier",
                options=["HIGH", "MEDIUM", "LOW"],
                default=["HIGH", "MEDIUM"]
            )
        with f2:
            min_value = st.number_input(
                "Minimum Trailing 12M Spend (£)",
                min_value=0.0,
                max_value=float(batch_df["trailing_12m_spend"].max()),
                value=100.0,
                step=50.0
            )
        with f3:
            countries = ["All Countries"] + sorted(batch_df["country"].dropna().unique().tolist())
            selected_country = st.selectbox("Filter by Country", countries)

        filtered_df = batch_df[
            (batch_df["risk_tier"].isin(selected_tiers)) &
            (batch_df["trailing_12m_spend"] >= min_value)
        ]
        if selected_country != "All Countries":
            filtered_df = filtered_df[filtered_df["country"] == selected_country]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Targeted Customers", f"{len(filtered_df):,}")
        k2.metric("Trailing 12M Revenue at Risk", f"£{filtered_df['expected_revenue_at_risk'].sum():,.2f}")
        k3.metric("Avg Churn Probability", f"{filtered_df['churn_probability'].mean():.1%}" if len(filtered_df) else "0.0%")
        k4.metric(
            "High-Risk VIPs (>£1k)",
            f"{len(filtered_df[(filtered_df['risk_tier'] == 'HIGH') & (filtered_df['trailing_12m_spend'] >= 1000)]):,}"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        display_cols = [
            "customer_id", "country", "risk_tier", "churn_probability",
            "trailing_12m_spend", "expected_revenue_at_risk",
            "recency_days", "frequency", "primary_risk_driver"
        ]
        st.dataframe(
            filtered_df[display_cols].style.format({
                "churn_probability": "{:.1%}",
                "trailing_12m_spend": "£{:,.2f}",
                "expected_revenue_at_risk": "£{:,.2f}"
            }),
            use_container_width=True,
            height=430
        )

        csv_bytes = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Retention List (CSV)",
            data=csv_bytes,
            file_name="weekly_retention_priority_list.csv",
            mime="text/csv",
            type="primary"
        )

# ==============================================================================
# Tab 2: Single Customer Simulator (Derived features computed automatically)
# ==============================================================================
with tab_sim:
    if "prediction_result" not in st.session_state:
        st.session_state.prediction_result = None

    col_inputs, col_output = st.columns([1.25, 1], gap="large")

    with col_inputs:
        st.subheader("Customer Behavioral Profile")
        c1, c2 = st.columns(2)

        with c1:
            recency = st.slider("Recency (Days since last order)", 0, 180, 65)
            frequency = st.number_input("Frequency (Total Orders)", min_value=1, max_value=500, value=6)
            trailing_spend = st.number_input("Trailing 12M Net Spend (£)", min_value=0.0, max_value=100000.0, value=1450.00)
            avg_order_val = st.number_input("Avg Order Value (£)", min_value=1.0, max_value=10000.0, value=241.00)
            total_items = st.number_input("Total Items Bought", min_value=1, max_value=50000, value=120)

        with c2:
            unique_products = st.number_input("Unique Products Bought", min_value=1, max_value=5000, value=35)
            is_one_time = 1 if frequency == 1 else 0
            observed_span = st.slider(
                "Observed Purchase Span (Days)",
                min_value=0,
                max_value=700,
                value=0 if is_one_time == 1 else 260,
                disabled=(is_one_time == 1),
                help="Automatically set to 0 for one-time buyers."
            )
            if is_one_time == 1:
                observed_span = 0
                avg_days = None
                recency_gap_ratio = None
            else:
                avg_days = round(observed_span / (frequency - 1), 1)
                recency_gap_ratio = round(recency / avg_days, 2) if avg_days > 0 else None

            st.caption(
                f"Derived Pace: **{'N/A (One-Time Buyer)' if avg_days is None else f'{avg_days} days/order | Recency/Gap Ratio: {recency_gap_ratio}x'}**"
            )
            return_rate = st.slider("Return / Cancellation Rate", 0.00, 1.00, 0.05)
            country = st.selectbox("Country", [
                "United Kingdom", "Germany", "France", "EIRE", "Spain",
                "Netherlands", "Belgium", "Switzerland", "Portugal", "Other"
            ])

        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button("🚀 Predict Churn Risk", type="primary", use_container_width=True)

        if predict_clicked:
            payload = {
                "country": country,
                "recency_days": recency,
                "frequency": frequency,
                "trailing_12m_spend": trailing_spend,
                "avg_order_value": avg_order_val,
                "total_items_bought": total_items,
                "unique_products": unique_products,
                "observed_purchase_span_days": observed_span,
                "is_one_time_buyer": is_one_time,
                "avg_days_between_orders": avg_days,
                "recency_to_gap_ratio": recency_gap_ratio,
                "return_rate": return_rate
            }
            try:
                response = requests.post(API_PREDICT_URL, json=payload, timeout=5)
                response.raise_for_status()
                st.session_state.prediction_result = response.json()
            except requests.exceptions.RequestException as err:
                st.error(f"⚠️ API request failed: {err}. Ensure `uvicorn app:app --reload` is running.")

    with col_output:
        st.subheader("Churn Risk & Financial Impact")

        res = st.session_state.prediction_result
        if res is None:
            st.info("Adjust customer parameters on the left and click **🚀 Predict Churn Risk** to score via FastAPI.")
        else:
            prob_pct = res["churn_probability"] * 100
            tier = res["risk_tier"]
            rev_at_risk = res["expected_revenue_at_risk"]

            tier_styles = {
                "HIGH": ("#FF4B4B", "HIGH CHURN RISK"),
                "MEDIUM": ("#FFA500", "MEDIUM RISK"),
                "LOW": ("#00CC66", "LOW RISK (LOYAL)")
            }
            color, status_title = tier_styles.get(tier, ("#FFA500", "MEDIUM RISK"))

            st.markdown(
                f"""
                <div style="background-color: #1E2129; padding: 22px; border-radius: 12px; border-left: 8px solid {color}; text-align: center; margin-bottom: 16px;">
                    <p style="color: #A0A5B1; font-size: 16px; margin-bottom: 4px;">Churn Probability</p>
                    <h1 style="color: {color}; font-size: 64px; font-weight: 800; margin: 0; line-height: 1.1;">{prob_pct:.1f}%</h1>
                    <p style="color: {color}; font-size: 18px; font-weight: 700; margin-top: 8px; margin-bottom: 4px;">{status_title}</p>
                    <p style="color: #E0E0E0; font-size: 14px; margin: 0;">{res["recommended_action"]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            m1, m2 = st.columns(2)
            m1.metric("Trailing 12M Spend", f"£{trailing_spend:,.2f}")
            m2.metric("Expected Revenue at Risk", f"£{rev_at_risk:,.2f}")

            if res.get("top_drivers"):
                st.markdown("**Top Factors Driving This Customer's Score (Local SHAP Log-Odds):**")
                for d in res["top_drivers"]:
                    arrow = "🔺" if d["shap_impact"] > 0 else "🔻"
                    st.caption(f"{arrow} `{d['feature']}`: {d['direction']} (SHAP: {d['shap_impact']:+.3f})")

        st.divider()
        img_tab1, img_tab2 = st.tabs(["Global SHAP Importance", "OOT Calibration Curve"])
        with img_tab1:
            if SHAP_IMAGE_PATH.exists():
                st.image(str(SHAP_IMAGE_PATH), caption="Global Feature Importance (OOT Validation)")
        with img_tab2:
            if CALIBRATION_IMAGE_PATH.exists():
                st.image(str(CALIBRATION_IMAGE_PATH), caption="Probability Calibration on Out-of-Time Test Set")