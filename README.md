# End-to-End Customer Churn Prediction & Retention System

An enterprise-grade Machine Learning pipeline that transforms 1M+ raw e-commerce transactions into actionable customer retention insights using **PostgreSQL**, **Scikit-Learn**, **LightGBM**, **SHAP**, **FastAPI**, and **Streamlit**.

## Architecture & Workflow
1. **Data Engineering & Leakage Prevention (PostgreSQL):**
   - Parsed 1M+ raw retail transactions (handling mixed date formats and Excel serial timestamps).
   - Applied a strict temporal split (cutoff_date = max_date - 90 days) to separate the feature observation window from the churn target window, preventing data leakage.
   - Engineered RFM metrics alongside behavioral features (unique_products, avg_days_between_orders, customer_tenure_days, return_rate) using CTEs and Window Functions (PERCENT_RANK, NTILE).

2. **Modeling & Explainability (Python / LightGBM / SHAP):**
   - Built a leakage-free ColumnTransformer + Pipeline (StandardScaler, OneHotEncoder, SimpleImputer).
   - Benchmarked Logistic Regression (ROC-AUC: 0.7972) against LightGBM (ROC-AUC: 0.8036, Recall: 0.79 on churners).
   - Leveraged **SHAP** values to identify top churn drivers: Recency, Purchase Frequency, Product Diversity (unique_products), and Inter-Order Interval.

3. **Deployment (FastAPI & Streamlit):**
   - **REST API (app.py):** Real-time churn probability scoring with Pydantic input validation and automated risk tiering.
   - **Interactive Dashboard (dashboard.py):** Business-facing simulator for retention teams with global SHAP explainability.

![SHAP Summary](shap_summary.png)

## Quickstart
    pip install -r requirements.txt
    uvicorn app:app --host 127.0.0.1 --port 8000
    streamlit run dashboard.py