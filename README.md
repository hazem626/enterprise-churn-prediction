# Retail Customer Churn Prediction & Retention Prioritization System

An end-to-end Machine Learning and decision-support system built on **1M+ retail transactions** (Online Retail II) to identify at-risk active customers, quantify **trailing-12-month revenue at risk**, and generate prioritized weekly retention lists with **SHAP** explanations.

---

## Business Problem & Temporal Design

In retail retention campaigns, marketing budgets are finite. Contacting every high-probability customer wastes budget on low-spend one-time buyers, while targeting long-lapsed customers (>180 days inactive) yields minimal win-back ROI.

To prevent temporal data leakage, transactions in **PostgreSQL** (`feature_engineering.sql`) are partitioned into non-overlapping rolling snapshots restricted to the **active customer base (`recency_days <= 180`)**:

    |<--- Historical Observation Window --->|<--- 90-Day Target Window --->|
    |  train_snap_1 (cutoff: T - 270d)      |  Churn label (T-270d to T-180d)  [3,347 customers]
    |  train_snap_2 (cutoff: T - 180d)      |  Churn label (T-180d to T-90d)   [2,639 customers]
    |  oot_test     (cutoff: T - 90d)       |  Future OOT Test (T-90d to T)    [2,784 customers]
    |  live_scoring (cutoff: T = Max Date)  |  Active Base Batch Scoring       [3,474 customers]

* **Leakage Guards:** All features (`recency_days`, `frequency`, `trailing_12m_spend`, `avg_order_value`, `total_items_bought`, `unique_products`, `observed_purchase_span_days`, `is_one_time_buyer`, `avg_days_between_orders`, `recency_to_gap_ratio`, `return_rate`) are computed strictly up to each snapshot's `cutoff_date`, verified by temporal assertions in `Code.ipynb`.

---

## Out-of-Time (OOT) Validation & Financial Lift

Models were evaluated via **5-Fold Group Cross-Validation** (grouped by `customer_id` across `5,986` historical rows, `54.09%` churn rate) and tested once on the future **Out-of-Time test snapshot** (`2,784` active customers, `38.18%` churn rate):

| Model | 5-Fold Group CV ROC-AUC | OOT Test ROC-AUC (95% CI) | OOT PR-AUC | OOT Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Recency Only) | 0.6798 (±0.0126) | 0.6562 [0.6360, 0.6781] | 0.5292 | 0.2394 |
| Logistic Regression (`log1p` scaled) | 0.7818 (±0.0202) | 0.7658 [0.7480, 0.7827] | 0.6304 | 0.2108 |
| **LightGBM Classifier** | **0.7865 (±0.0187)** | **0.7701 [0.7538, 0.7863]** | **0.6501** | **0.2047** |

* **Calibration:** LightGBM improves Brier Score from `0.2613` (constant base-rate predictor) down to **`0.2047`**.
* **Top-20% Campaign Targeting Lift (Trailing 12M Lost Spend Captured on OOT):**
  * **Random Targeting:** `~20.0%`
  * **Probability-Only Ranking:** `19.0%` *(high-probability customers skew toward low-spend one-time buyers)*
  * **Value-Only Ranking (`trailing_12m_spend`):** `32.2%`
  * **Model Expected Value (`churn_prob × trailing_12m_spend`):** **`45.8%`** *(+13.6 percentage points over value-only ranking)*

![Global SHAP Importance](shap_summary.png)
![OOT Calibration Curve](calibration_curve.png)

---

## Architecture & Project Structure

* **Primary Product (Batch Scoring):** Re-fits on historical snapshots and generates `batch_retention_priority.csv` ranking **3,474 active customers** by Expected Revenue at Risk alongside their top positive SHAP risk driver (in log-odds) and actual feature value.
* **Model-Serving Demo (FastAPI + Streamlit):** Decoupled REST API (`app.py`) with Pydantic cross-field validation consumed by an interactive Streamlit dashboard (`dashboard.py`) for batch filtering/export and single-customer what-if simulation.

    ├── feature_engineering.sql   # Multi-snapshot PostgreSQL CTE pipeline
    ├── Code.ipynb                # GroupKFold CV, OOT backtesting, bootstrap CIs, calibration & SHAP
    ├── config.py                 # Centralized paths, API settings, and risk thresholds
    ├── app.py                    # FastAPI model-serving endpoint with local SHAP explanations
    ├── dashboard.py              # Two-tab Streamlit UI (Batch Priority List + API Simulator)
    ├── shap_summary.png          # OOT global feature importance plot
    ├── calibration_curve.png     # OOT probability calibration plot
    └── requirements.txt          # Pinned Python dependencies

---

## Quickstart

    # 1. Install dependencies
    pip install -r requirements.txt

    # 2. Generate dataset snapshots via feature_engineering.sql (PostgreSQL) and run Code.ipynb

    # 3. Start FastAPI model-serving backend (Terminal 1)
    uvicorn app:app --reload

    # 4. Launch Streamlit decision dashboard (Terminal 2)
    streamlit run dashboard.py

---

## Limitations & Next Steps

1. **Seasonality & Single OOT Window:** Online Retail II ends in early December, placing the OOT target window during Q4 peak shopping while live scoring falls immediately post-holiday. Expanding to multiple rolling OOT windows across a multi-year dataset would better capture seasonal shifts.
2. **Prediction vs. Causal Uplift:** High churn probability identifies *who* is likely to lapse, not *who* will be persuaded by a discount. An **A/B test** or **Uplift Modeling** experiment is required before deploying automated incentives.
3. **Production Automation:** Containerizing the FastAPI/Streamlit services via Docker and scheduling weekly SQL + batch scoring runs via Airflow or GitHub Actions.