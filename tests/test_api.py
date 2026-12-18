import numpy as np
from fastapi.testclient import TestClient

from app.main import FEATURES, app

client = TestClient(app)


def make_row(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {f: float(rng.normal()) for f in FEATURES}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert 0 < body["threshold"] < 1


def test_predict_returns_valid_response():
    r = client.post("/predict", json={"features": make_row()})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])


def test_missing_feature_returns_422():
    row = make_row()
    row.pop(FEATURES[0])
    r = client.post("/predict", json={"features": row})
    assert r.status_code == 422


def test_non_numeric_feature_returns_422():
    row = make_row()
    row[FEATURES[0]] = "abc"
    r = client.post("/predict", json={"features": row})
    assert r.status_code == 422
