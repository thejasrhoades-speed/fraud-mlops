"""Train a tiny model on synthetic data so CI can run without the real dataset."""
from pathlib import Path

import joblib
import numpy as np
from xgboost import XGBClassifier

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

rng = np.random.default_rng(42)
X = rng.normal(size=(2000, len(FEATURES)))
y = (X[:, FEATURES.index("V14")] + X[:, FEATURES.index("V12")] < -2).astype(int)

model = XGBClassifier(n_estimators=20, max_depth=3, random_state=42)
model.fit(X, y)

Path("models").mkdir(exist_ok=True)
joblib.dump({"model": model, "threshold": 0.5}, "models/model.joblib")
print("Saved CI model to models/model.joblib")
