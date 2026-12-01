"""Train a churn classifier. Saves model.pkl + model_metrics.json."""
import json
import pickle
from datetime import datetime, timezone

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# 1. Synthetic churn-like dataset.
#    Replace this with a real feature builder later — the rest stays the same.
X, y = make_classification(
    n_samples=5000,
    n_features=8,
    n_informative=5,
    n_redundant=1,
    weights=[0.85, 0.15],   # ~15% churn — realistic imbalance
    flip_y=0.05,             # label noise
    random_state=RANDOM_STATE,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 2. Pipeline — same object does preprocessing + inference.
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])
pipe.fit(X_train, y_train)

# 3. Evaluate.
y_proba = pipe.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

metrics = {
    "model_version": f"lr-v1-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}",
    "trained_at": datetime.now(timezone.utc).isoformat(),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "positive_rate": float(y.mean()),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "pr_auc": float(average_precision_score(y_test, y_proba)),
    "brier": float(brier_score_loss(y_test, y_proba)),
    "precision_at_0_5": float(precision_score(y_test, y_pred, zero_division=0)),
    "recall_at_0_5": float(recall_score(y_test, y_pred, zero_division=0)),
}

with open("model.pkl", "wb") as f:
    pickle.dump(pipe, f)

with open("model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
