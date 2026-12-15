import logging
from typing import Optional
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from lightgbm import LGBMClassifier

from config import MODEL_PATH, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load serialized pipeline and metadata
try:
    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        pipeline = artifact["pipeline"]
        feature_columns = artifact["feature_columns"]
        model_name = artifact.get("model_name", "Churn Model")
    else:
        pipeline = artifact
        feature_columns = None
        model_name = "Churn Model"
except Exception as e:
    logger.exception("Critical error loading model pipeline")
    raise RuntimeError("Failed to initialize model pipeline.") from e

# Initialize SHAP explainer for per-customer local drivers
preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]
local_explainer = shap.TreeExplainer(classifier) if isinstance(classifier, LGBMClassifier) else None

app = FastAPI(
    title="Customer Churn Prediction & Retention API",
    description="Model-serving demo returning churn probability, trailing-12m revenue at risk, and local SHAP drivers.",
    version="3.0.0"
)


class CustomerFeatures(BaseModel):
    country: str = Field(..., example="United Kingdom")
    recency_days: int = Field(..., ge=0, le=180, example=45)
    frequency: int = Field(..., ge=1, example=6)
    trailing_12m_spend: float = Field(..., ge=0, example=1450.50)
    avg_order_value: float = Field(..., gt=0, example=241.75)
    total_items_bought: int = Field(..., ge=1, example=120)
    unique_products: int = Field(..., ge=1, example=35)
    observed_purchase_span_days: int = Field(..., ge=0, example=260)
    is_one_time_buyer: int = Field(..., ge=0, le=1, example=0)
    avg_days_between_orders: Optional[float] = Field(None, ge=0, example=52.0)
    recency_to_gap_ratio: Optional[float] = Field(None, ge=0, example=0.87)
    return_rate: float = Field(..., ge=0.0, le=1.0, example=0.05)

    @model_validator(mode="after")
    def validate_behavioral_consistency(self):
        if self.frequency == 1:
            if self.observed_purchase_span_days != 0:
                raise ValueError("One-time buyers (frequency=1) must have observed_purchase_span_days=0.")
            if self.avg_days_between_orders is not None or self.recency_to_gap_ratio is not None:
                raise ValueError("One-time buyers cannot have inter-order gap metrics.")
        else:
            if self.avg_days_between_orders is not None and self.avg_days_between_orders > 0:
                expected_span = round(self.avg_days_between_orders * (self.frequency - 1), 1)
                if abs(self.observed_purchase_span_days - expected_span) > 2.0:
                    raise ValueError(
                        f"Inconsistent span: for frequency={self.frequency} and gap={self.avg_days_between_orders}, "
                        f"observed_purchase_span_days should be ~{expected_span}."
                    )
        return self


def get_top_customer_drivers(input_df: pd.DataFrame, top_n: int = 3) -> list[dict]:
    """Extract top local SHAP drivers in log-odds for a single customer."""
    if local_explainer is None:
        return []
    transformed = preprocessor.transform(input_df)
    feature_names = preprocessor.get_feature_names_out()
    shap_vals = local_explainer.shap_values(transformed)
    row_shap = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]

    indices = np.argsort(np.abs(row_shap))[::-1][:top_n]
    drivers = []
    for idx in indices:
        clean_name = (
            feature_names[idx]
            .replace("skew__", "")
            .replace("num__", "")
            .replace("bin__", "")
            .replace("cat__", "")
        )
        impact = float(row_shap[idx])
        drivers.append({
            "feature": clean_name,
            "shap_impact": round(impact, 4),
            "direction": "Increases Churn Risk" if impact > 0 else "Reduces Churn Risk"
        })
    return drivers


@app.get("/")
def health_check():
    return {"status": "healthy", "model": model_name}


@app.post("/predict")
def predict_churn(customer: CustomerFeatures):
    try:
        data_dict = customer.model_dump()
        if data_dict["avg_days_between_orders"] is None:
            data_dict["avg_days_between_orders"] = np.nan
        if data_dict["recency_to_gap_ratio"] is None:
            data_dict["recency_to_gap_ratio"] = np.nan

        input_df = pd.DataFrame([data_dict])
        if feature_columns:
            input_df = input_df[feature_columns]

        churn_prob = float(pipeline.predict_proba(input_df)[0][1])
        is_churned = int(churn_prob >= 0.5)
        revenue_at_risk = round(churn_prob * customer.trailing_12m_spend, 2)

        if churn_prob >= HIGH_RISK_THRESHOLD:
            risk_tier = "HIGH"
            risk_label = "High Risk (Priority Retention Segment)"
            recommended_action = "Priority Action: Include in targeted retention campaign or personalized win-back outreach."
        elif churn_prob >= MEDIUM_RISK_THRESHOLD:
            risk_tier = "MEDIUM"
            risk_label = "Medium Risk (Engagement Segment)"
            recommended_action = "Proactive Engagement: Recommend complementary products & loyalty incentives."
        else:
            risk_tier = "LOW"
            risk_label = "Low Risk (Active Loyal Customer)"
            recommended_action = "Healthy Customer: Maintain standard lifecycle engagement & cross-sell."

        top_drivers = get_top_customer_drivers(input_df, top_n=3)

        return {
            "churn_probability": round(churn_prob, 4),
            "churn_prediction": is_churned,
            "risk_tier": risk_tier,
            "risk_level": risk_label,
            "recommended_action": recommended_action,
            "expected_revenue_at_risk": revenue_at_risk,
            "top_drivers": top_drivers
        }
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal error while generating churn prediction.")