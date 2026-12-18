import pandas as pd
from fastapi.testclient import TestClient

from app.main import FEATURES, app

client = TestClient(app)


def sample_row(label: int) -> dict:
    df = pd.read_csv("data/creditcard.csv")
    return df[df.Class == label].drop(columns="Class").iloc[0].to_dict()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_fraud():
    r = client.post("/predict", json={"features": sample_row(1)})
    assert r.status_code == 200
    body = r.json()
    assert body["is_fraud"] is True
    assert body["fraud_probability"] > body["threshold"]


def test_predict_legit():
    r = client.post("/predict", json={"features": sample_row(0)})
    assert r.status_code == 200
    assert r.json()["is_fraud"] is False


def test_missing_feature_returns_422():
    row = sample_row(0)
    row.pop(FEATURES[0])
    r = client.post("/predict", json={"features": row})
    assert r.status_code == 422
