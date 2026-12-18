from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path("models/model.joblib")
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

artifact = joblib.load(MODEL_PATH)
model, threshold = artifact["model"], artifact["threshold"]

app = FastAPI(title="Fraud Detection API")


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "threshold": threshold}


@app.post("/predict")
def predict(tx: Transaction):
    missing = [f for f in FEATURES if f not in tx.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    X = pd.DataFrame([tx.features])[FEATURES]
    proba = float(model.predict_proba(X)[:, 1][0])
    return {
        "fraud_probability": proba,
        "is_fraud": proba >= threshold,
        "threshold": threshold,
    }
