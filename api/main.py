from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0"
)

# Load model
 
MODEL_PATH = "model/xgb_model.pkl"
 
if Path(MODEL_PATH).exists():
    model = joblib.load(MODEL_PATH)
else:
    model = None


# Input schema
class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get("/")
def home():
    return {"message": "Credit Card Fraud Detection API"}


@app.post("/predict")
def predict(transaction: Transaction):

    if model is None:
        return {
            "error": "Model file not available"
        }

    data = pd.DataFrame([transaction.dict()])

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]

    return {
        "prediction": int(prediction),
        "fraud_probability": float(probability)
    }