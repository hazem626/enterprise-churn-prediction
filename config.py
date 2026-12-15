from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_pipeline.joblib"
SHAP_IMAGE_PATH = BASE_DIR / "shap_summary.png"
CALIBRATION_IMAGE_PATH = BASE_DIR / "calibration_curve.png"
BATCH_PRIORITY_PATH = BASE_DIR / "batch_retention_priority.csv"

API_HOST = "127.0.0.1"
API_PORT = 8000
API_PREDICT_URL = f"http://{API_HOST}:{API_PORT}/predict"

# Unified risk thresholds shared across API and dashboard
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40