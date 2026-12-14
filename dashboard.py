import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

@st.cache_resource
def load_pipeline():
    return joblib.load("churn_pipeline.joblib")

pipeline = load_pipeline()

st.title("📊 Enterprise Customer Churn Prediction")
st.markdown("Real-time churn probability scoring & behavioral risk analysis.")
st.divider()

col_inputs, col_output = st.columns([1.3, 1], gap="large")

with col_inputs:
    st.subheader("Customer Behavioral Profile")
    c1, c2 = st.columns(2)
    
    with c1:
        recency = st.slider("Recency (Days since last order)", 0, 600, 153)
        frequency = st.number_input("Frequency (Total Orders)", min_value=1, max_value=500, value=11)
        monetary = st.number_input("Total Monetary Value (£)", min_value=0.0, max_value=100000.0, value=1450.00)
        avg_order_val = st.number_input("Avg Order Value (£)", min_value=0.0, max_value=10000.0, value=241.00)
        total_items = st.number_input("Total Items Bought", min_value=1, max_value=50000, value=120)
        unique_products = st.number_input("Unique Products Bought", min_value=1, max_value=5000, value=35)

    with c2:
        tenure = st.slider("Customer Tenure (Days)", 0, 700, 310)
        avg_days = st.number_input("Avg Days Between Orders (-1 if 1 order)", min_value=-1.0, max_value=1000.0, value=51.90)
        return_rate = st.slider("Return / Cancellation Rate", 0.00, 1.00, 0.05)
        spending_pct = st.slider("Spending Percentile (0 to 1)", 0.00, 1.00, 0.72)
        spending_q = st.selectbox("Spending Quartile (1=Low, 4=VIP)", [1, 2, 3, 4], index=2)
        country = st.selectbox("Country", [
            "United Kingdom", "Germany", "France", "EIRE", "Spain", 
            "Netherlands", "Belgium", "Switzerland", "Portugal", "Other"
        ])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🚀 Predict Churn Risk", type="primary")

with col_output:
    st.subheader("Churn Risk Assessment")
    
    input_data = pd.DataFrame([{
        "recency_days": recency,
        "frequency": frequency,
        "monetary_value": monetary,
        "avg_order_value": avg_order_val,
        "total_items_bought": total_items,
        "unique_products": unique_products,
        "customer_tenure_days": tenure,
        "avg_days_between_orders": avg_days,
        "return_rate": return_rate,
        "spending_percentile": spending_pct,
        "spending_quartile": spending_q,
        "country": country
    }])

    prob = pipeline.predict_proba(input_data)[0][1]
    prob_pct = prob * 100

    if prob >= 0.65:
        color = "#FF4B4B"
        status = "HIGH CHURN RISK"
        action = "Immediate Action: Send personalized retention voucher or VIP win-back offer."
    elif prob >= 0.35:
        color = "#FFA500"
        status = "MEDIUM RISK"
        action = "Proactive Engagement: Recommend complementary products & loyalty points."
    else:
        color = "#00CC66"
        status = "LOW RISK (LOYAL)"
        action = "Healthy Customer: Maintain standard engagement & cross-sell campaigns."

    st.markdown(
        f"""
        <div style="background-color: #1E2129; padding: 25px; border-radius: 12px; border-left: 8px solid {color}; text-align: center; margin-bottom: 20px;">
            <p style="color: #A0A5B1; font-size: 18px; margin-bottom: 5px;">Churn Probability</p>
            <h1 style="color: {color}; font-size: 72px; font-weight: 800; margin: 0; line-height: 1.1;">{prob_pct:.1f}%</h1>
            <p style="color: {color}; font-size: 20px; font-weight: 700; margin-top: 10px; margin-bottom: 5px;">{status}</p>
            <p style="color: #E0E0E0; font-size: 14px; margin: 0;">{action}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image("shap_summary.png", caption="Global Feature Importance (SHAP)")