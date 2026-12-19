# Fraud Detection MLOps Pipeline

[![CI](https://github.com/thejasrhoades-speed/fraud-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/thejasrhoades-speed/fraud-mlops/actions/workflows/ci.yml)

An end-to-end credit card fraud detection project: a cost-tuned XGBoost model, experiment tracking with MLflow, dataset versioning with DVC, a FastAPI prediction service, a Docker image, CI on GitHub Actions, and data drift monitoring with Evidently.

## Architecture

| Stage | Tool | Where |
|---|---|---|
| Data versioning | DVC | `data/creditcard.csv.dvc` |
| Training and tuning | XGBoost, scikit-learn | `src/train.py` |
| Experiment tracking | MLflow | `mlflow.db`, `mlruns/` (local) |
| Serving | FastAPI + Uvicorn | `app/main.py` |
| Packaging | Docker | `Dockerfile` |
| Tests and CI | pytest, GitHub Actions | `tests/`, `.github/workflows/ci.yml` |
| Drift monitoring | Evidently, SciPy | `src/monitor.py` |

## Dataset

The [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions, of which 492 are fraud (0.17%). Features are `Time`, `Amount` and 28 anonymised PCA components (`V1` to `V28`). The data is split into train, validation and test sets; the test set (56,962 transactions, 98 of them fraud) is only used for final reporting.

## Results

Fraud is rare and a missed fraud costs far more than a false alarm, so the model is judged on business cost, not accuracy. I assume a 100:1 cost ratio (a missed fraud costs 100, a false alarm costs 1). For each run, the decision threshold is chosen on the validation set to minimise that cost, then evaluated once on the untouched test set.

All runs use `max_depth=5`, `learning_rate=0.05`, up to 500 trees with early stopping on PR-AUC. Only `scale_pos_weight` (spw) changes.

| Run | spw | Threshold | Precision | Recall | PR-AUC | ROC-AUC | Test cost |
|---|---|---|---|---|---|---|---|
| **Selected** | 1 | 0.02 | 0.588 | 0.888 | 0.877 | 0.977 | **1161** |
| | 10 | 0.01 | 0.383 | 0.888 | 0.875 | 0.977 | 1240 |
| | 25 | 0.13 | 0.268 | 0.867 | 0.697 | 0.966 | 1532 |
| | 578 (class ratio) | 0.39 | 0.101 | 0.898 | 0.688 | 0.977 | 1782 |

The selected model's test-set confusion matrix works out to 87 frauds caught, 11 missed, and 61 false alarms out of 56,864 legitimate transactions (a false positive rate of 0.11%).

**Takeaways**

- Heavy class weighting (the usual neg/pos ratio of about 578) gave the worst result. It distorts the probabilities, so the model needed a much higher threshold and still produced the most false alarms. Leaving `scale_pos_weight=1` and tuning the threshold instead gave the lowest cost.
- ROC-AUC barely differs between runs (0.966 to 0.977), which is why it is a poor metric for this problem. PR-AUC and cost separate the runs clearly.
- The test set has only 98 fraud cases, so one more or fewer catch moves recall by about one point. Treat these numbers as indicative, not exact.

**Why the threshold is 0.02**

With a 100:1 cost ratio, a transaction is worth flagging whenever its fraud probability exceeds roughly 1/101, about 1%. The tuned threshold of 0.02 is in that range. The result is high recall (89%) at modest precision (59%): the model accepts more false alarms in exchange for catching most fraud. If your real costs differ, change `COST_FN` and `COST_FP` in `src/train.py` and retrain; the threshold follows.

## Screenshots

**MLflow experiment tracking** (4 runs, only `scale_pos_weight` changes)

![MLflow runs](docs/images/mlflow-runs.png)

**FastAPI prediction service** (`POST /predict` returning a fraud probability and decision)

![API docs](docs/images/api-docs.png)

## Drift monitoring

`src/monitor.py` uses Evidently to compare a reference sample against new batches. A clean batch shows only chance-level drift (1 of 29 columns by KS test), while a simulated shift (Amount x3, V4/V10/V14/V17 moved) is flagged on exactly those five columns, which Evidently's per-column report ranks by drift score.

![Drift report](docs/images/drift-report.png)

Evidently only labels the whole dataset as drifted when more than half of the columns drift, so 5 of 29 columns (17%) does not trip that dataset-level flag.

```bash
python -m src.monitor   # writes reports/drift_baseline.html and reports/drift_shifted.html
```

This needs `data/creditcard.csv` and `pandas<3` (pinned in `requirements.txt`), because Evidently 0.7 does not import with pandas 3.

## Run with Docker

`models/` is not in Git, so train first (`python -m src.train --spw 1`), then build:

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

Then open http://localhost:8000/docs, or send a request (the model expects `Time`, `V1` to `V28` and `Amount`):

```bash
python - << 'EOF' | curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d @-
import json
feats = {f"V{i}": 0.0 for i in range(1, 29)}
feats["Time"] = 0.0
feats["Amount"] = 100.0
print(json.dumps({"features": feats}))
EOF
```

Example response: `{"fraud_probability": 4.9e-05, "is_fraud": false, "threshold": 0.02}`

## Project structure

```
app/main.py                FastAPI service (loads models/model.joblib)
src/train.py               Training, threshold tuning, MLflow logging
src/monitor.py             Evidently drift reports (baseline vs shifted batch)
scripts/make_ci_model.py   Builds a tiny stand-in model for CI
tests/test_api.py          API tests (no dataset or real model needed)
data/creditcard.csv.dvc    DVC pointer to the dataset
docs/images/               Screenshots used in this README
Dockerfile                 Serving image
requirements-serve.txt     Pinned serving dependencies
.github/workflows/ci.yml   CI pipeline
```

## Getting started

```bash
git clone https://github.com/thejasrhoades-speed/fraud-mlops.git
cd fraud-mlops
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Get the data

The dataset is tracked with DVC. If a DVC remote is configured for your clone:

```bash
dvc pull
```

Otherwise download `creditcard.csv` from Kaggle and place it in `data/`.

### Train

```bash
python -m src.train --spw 1
```

This logs a run to MLflow and writes `models/model.joblib`, which contains the model and its tuned threshold. Browse runs with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Serve the API

```bash
uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive docs.

- `GET /health` returns `{"status": "ok", "threshold": 0.02}`
- `POST /predict` takes `{"features": {"Time": ..., "V1": ..., ..., "Amount": ...}}` with all 30 features and returns:

```json
{"fraud_probability": 0.984, "is_fraud": true, "threshold": 0.02}
```

A missing feature returns an error naming the missing features.

### Tests

```bash
python -m pytest -q
```

The tests check the API contract (health, valid response shape, missing and non-numeric features) rather than specific predictions, so they pass with both the real model and the stand-in.

## CI

On every push and pull request, GitHub Actions installs the serving dependencies, trains a small stand-in model on synthetic data (the real model and dataset are not in Git), and runs the test suite.

## Limitations and next steps

- Costs (100:1) are assumed, not measured from a real business.
- The test set contains only 98 fraud cases, so metrics have wide uncertainty.
- `Time` is seconds since the first transaction in the dataset, which would not be a meaningful feature in production.
- The drift scenario is simulated, not real production data.

Next steps:

- Trigger retraining automatically when more than 20% of features drift (run `src/monitor.py` on a schedule).
- Version models with `dvc add models/model.joblib` or the MLflow Model Registry, and have the API load the production version.
- Use real batches from production logs, and account for fraud labels arriving days or weeks late.
- Push the Docker image to a registry from CI.