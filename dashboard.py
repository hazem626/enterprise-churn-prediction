import sys
sys.path.append(r"C:\Users\computer store\AppData\Roaming\Python\Python312\site-packages")

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.joblib")

pipeline = load_model()

st.title("Customer Churn Prediction & Retention System")
st.markdown("Predict customer churn probability based on **PostgreSQL RFM & Behavioral Analytics**.")

col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Customer Behavioral Profile")
    c1, c2 = st.columns(2)
    
    with c1:
        country = st.selectbox("Country", ["United Kingdom", "Germany", "France", "EIRE", "Spain", "Netherlands", "Other"])
        recency_days = st.slider("Recency (Days since last order)", 0, 600, 45)
        frequency = st.number_input("Frequency (Total Orders)", min_value=1, max_value=500, value=6)
        monetary_value = st.number_input("Total Monetary Value (£)", min_value=1.0, max_value=500000.0, value=1450.0)
        avg_order_value = st.number_input("Avg Order Value (£)", min_value=1.0, max_value=50000.0, value=241.0)
        total_items_bought = st.number_input("Total Items Bought", min_value=1, max_value=100000, value=120)

    with c2:
        unique_products = st.number_input("Unique Products Purchased", min_value=1, max_value=5000, value=35)
        customer_tenure_days = st.slider("Customer Tenure (Days)", 0, 700, 310)
        avg_days_between_orders = st.number_input("Avg Days Between Orders (-1 if 1 order)", min_value=-1.0, max_value=500.0, value=52.0)
        return_rate = st.slider("Return / Cancellation Rate", 0.0, 1.0, 0.05)
        spending_percentile = st.slider("Spending Percentile (0 to 1)", 0.0, 1.0, 0.72)
        spending_quartile = st.selectbox("Spending Quartile (1=Low, 4=VIP)", [1, 2, 3, 4], index=2)

    if st.button("Predict Churn Risk", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "country": country,
            "recency_days": recency_days,
            "frequency": frequency,
            "monetary_value": monetary_value,
            "avg_order_value": avg_order_value,
            "total_items_bought": total_items_bought,
            "unique_products": unique_products,
            "customer_tenure_days": customer_tenure_days,
            "avg_days_between_orders": avg_days_between_orders,
            "return_rate": return_rate,
            "spending_percentile": spending_percentile,
            "spending_quartile": spending_quartile
        }])
        
        prob = float(pipeline.predict_proba(input_data)[0][1])
        
        st.divider()
        st.metric(label="Churn Probability", value=f"{prob * 100:.1f}%")
        
        if prob >= 0.70:
            st.error("High Churn Risk — Action: Send personalized discount voucher immediately.")
        elif prob >= 0.40:
            st.warning("Medium Churn Risk — Action: Include in re-engagement email campaign.")
        else:
            st.success("Low Churn Risk — Action: Loyal customer, enroll in VIP rewards.")

with col2:
    st.subheader("Global Model Explainability (SHAP)")
    st.image("shap_summary.png", caption="Top Behavioral Drivers of Customer Churn", use_container_width=True)