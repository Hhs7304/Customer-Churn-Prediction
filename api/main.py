"""
api/main.py — FastAPI backend for churn prediction.
Run: uvicorn api.main:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib, json, os, io

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")

def load_artifacts():
    model    = joblib.load(os.path.join(MODEL_DIR, "churn_model.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    return model, encoders, scaler, metrics

try:
    model, encoders, scaler, metrics_data = load_artifacts()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    print(f"Model not loaded: {e}")

CATEGORICAL_COLS = [
    "gender","Partner","Dependents","PhoneService","MultipleLines",
    "InternetService","OnlineSecurity","OnlineBackup","DeviceProtection",
    "TechSupport","StreamingTV","StreamingMovies","Contract",
    "PaperlessBilling","PaymentMethod"
]
NUMERIC_COLS = ["SeniorCitizen","tenure","MonthlyCharges","TotalCharges"]

class CustomerInput(BaseModel):
    gender: str = Field(..., example="Male")
    SeniorCitizen: int = Field(..., example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., example=12)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="No")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="Yes")
    StreamingMovies: str = Field(..., example="Yes")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., example=70.35)
    TotalCharges: float = Field(..., example=1397.25)

def preprocess_input(data: dict):
    df = pd.DataFrame([data])
    for col in CATEGORICAL_COLS:
        if col in encoders:
            df[col] = encoders[col].transform(df[col].astype(str))
    df[NUMERIC_COLS] = scaler.transform(df[NUMERIC_COLS])
    return df

def get_risk_level(prob):
    if prob >= 0.70: return "High"
    if prob >= 0.40: return "Medium"
    return "Low"

def get_top_risk_factors(data):
    factors = []
    if data.get("Contract") == "Month-to-month":
        factors.append("Month-to-month contract (highest churn risk)")
    if data.get("tenure", 99) < 12:
        factors.append("Low tenure — customer is relatively new")
    if data.get("InternetService") == "Fiber optic":
        factors.append("Fiber optic users tend to churn more often")
    if data.get("OnlineSecurity") == "No":
        factors.append("No online security subscription")
    if data.get("MonthlyCharges", 0) > 80:
        factors.append("High monthly charges (above $80)")
    if data.get("PaymentMethod") == "Electronic check":
        factors.append("Electronic check correlates with higher churn")
    return factors[:4] or ["No major risk factors identified"]

@app.get("/")
def root():
    return {"message": "Churn Prediction API is running", "model_loaded": MODEL_LOADED}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_LOADED}

@app.get("/metrics")
def get_metrics():
    if not MODEL_LOADED:
        raise HTTPException(503, "Model not loaded. Run model/train.py first.")
    return metrics_data

@app.post("/predict")
def predict(customer: CustomerInput):
    if not MODEL_LOADED:
        raise HTTPException(503, "Model not loaded.")
    try:
        data  = customer.dict()
        X     = preprocess_input(data)
        prob  = float(model.predict_proba(X)[0][1])
        return {
            "churn_probability": round(prob, 4),
            "churn_prediction":  prob >= 0.5,
            "risk_level":        get_risk_level(prob),
            "top_risk_factors":  get_top_risk_factors(data),
        }
    except Exception as e:
        raise HTTPException(400, f"Prediction error: {e}")

@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not MODEL_LOADED:
        raise HTTPException(503, "Model not loaded.")
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        for col in ["customerID","Churn"]:
            if col in df.columns:
                df = df.drop(columns=[col])
        for col in CATEGORICAL_COLS:
            if col in encoders:
                df[col] = encoders[col].transform(df[col].astype(str))
        df[NUMERIC_COLS] = scaler.transform(df[NUMERIC_COLS])
        probs = model.predict_proba(df)[:,1]
        preds = (probs >= 0.5).astype(int)
        results = [{"row": i+1, "churn_probability": round(float(p),4),
                    "churn_prediction": bool(pred), "risk_level": get_risk_level(float(p))}
                   for i,(p,pred) in enumerate(zip(probs,preds))]
        return {"total_customers": len(results), "predicted_churners": int(sum(preds)),
                "churn_rate": round(float(preds.mean()),4), "predictions": results}
    except Exception as e:
        raise HTTPException(400, f"Batch error: {e}")
