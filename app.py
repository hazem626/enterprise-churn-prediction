import sys
sys.path.append(r"C:\Users\computer store\AppData\Roaming\Python\Python312\site-packages")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# تحميل الـ Pipeline المحفوظ
try:
    pipeline = joblib.load("churn_pipeline.joblib")
except Exception as e:
    raise RuntimeError(f"Failed to load model pipeline: {e}")

app = FastAPI(
    title="Enterprise Customer Churn Prediction API",
    description="Predicts customer churn probability using RFM & behavioral features extracted from PostgreSQL.",
    version="1.0.0"
)

# تعريف شكل البيانات المطلوبة والتحقق منها (Data Validation)
class CustomerFeatures(BaseModel):
    country: str = Field(..., example="United Kingdom")
    recency_days: int = Field(..., ge=0, example=45)
    frequency: int = Field(..., ge=1, example=6)
    monetary_value: float = Field(..., gt=0, example=1450.50)
    avg_order_value: float = Field(..., gt=0, example=241.75)
    total_items_bought: int = Field(..., ge=1, example=120)
    unique_products: int = Field(..., ge=1, example=35)
    customer_tenure_days: int = Field(..., ge=0, example=310)
    avg_days_between_orders: float = Field(..., example=52.0)
    return_rate: float = Field(..., ge=0.0, le=1.0, example=0.05)
    spending_percentile: float = Field(..., ge=0.0, le=1.0, example=0.72)
    spending_quartile: int = Field(..., ge=1, le=4, example=3)

@app.get("/")
def health_check():
    return {"status": "healthy", "model": "LightGBM Churn Pipeline"}

@app.post("/predict")
def predict_churn(customer: CustomerFeatures):
    try:
        # تحويل المدخلات لـ DataFrame بنفس أسماء أعمدة التدريب
        input_df = pd.DataFrame([customer.model_dump()])
        
        churn_prob = float(pipeline.predict_proba(input_df)[0][1])
        is_churned = int(churn_prob >= 0.5)
        
        # تصنيف مستوى الخطر لاتخاذ قرار تسويقي
        if churn_prob >= 0.70:
            risk_level = "High Risk (Immediate Retention Offer)"
        elif churn_prob >= 0.40:
            risk_level = "Medium Risk (Engagement Campaign)"
        else:
            risk_level = "Low Risk (Loyal Customer)"
            
        return {
            "churn_probability": round(churn_prob, 4),
            "churn_prediction": is_churned,
            "risk_level": risk_level
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))