import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

DATA_PATH = Path("data/creditcard.csv")
MODEL_PATH = Path("models/model.joblib")
SEED = 42

# Assumed business costs: a missed fraud hurts far more than a false alarm.
COST_FN = 100
COST_FP = 1


def best_threshold(y_true, proba):
    """Pick the probability cutoff that minimises total business cost."""
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        costs.append(fn * COST_FN + fp * COST_FP)
    return float(thresholds[int(np.argmin(costs))])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spw",
        type=float,
        default=None,
        help="scale_pos_weight (default: full class ratio, about 577)",
    )
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(DATA_PATH)
    X, y = df.drop(columns=["Class"]), df["Class"]

    # 60% train / 20% validation / 20% test, stratified because fraud is ~0.17%
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED
    )

    # Handle imbalance by weighting the rare fraud class
    if args.spw is not None:
        scale_pos_weight = args.spw
    else:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    params = {
        "n_estimators": 500,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(float(scale_pos_weight), 2),
        "eval_metric": "aucpr",
        "early_stopping_rounds": 30,
        "random_state": SEED,
        "n_jobs": -1,
    }

    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run(run_name=f"spw={params['scale_pos_weight']}_depth={args.max_depth}"):
        mlflow.log_params(params)
        mlflow.log_param("cost_fn", COST_FN)
        mlflow.log_param("cost_fp", COST_FP)

        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Tune the threshold on validation data, report on untouched test data
        threshold = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

        metrics = {
            "pr_auc": average_precision_score(y_test, proba),
            "roc_auc": roc_auc_score(y_test, proba),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "false_positive_rate": fp / (fp + tn),
            "threshold": threshold,
            "best_iteration": model.best_iteration,
            "test_cost": int(fn * COST_FN + fp * COST_FP),
        }
        mlflow.log_metrics(metrics)

        mlflow.xgboost.log_model(model, artifact_path="model")
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "threshold": threshold}, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))

        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()