"""Part 3: compare three models with 3-fold cross-validated AUC. Run from the repo root: python src/train.py"""
import os
import time

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tabicl import TabICLClassifier
from cleaning import clean, load_raw

SEED = 314
TEXT_COLUMNS = [
    "gender", "contract_type", "payment_method", "paperless_billing",
    "internet_service", "phone_service", "online_security", "tech_support",
]

df = clean(load_raw())

# Step 1: features X and target y
X = (
    df.drop(["customer_id", "churn"])
    .to_dummies(columns=TEXT_COLUMNS)
    .to_pandas()
    .astype(float)
)
y = df["churn"].to_numpy()

# Step 2: 3-fold stratified CV
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

# Step 3: evaluate all three models
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
    "TabICL": TabICLClassifier(random_state=SEED),
}

best_name, best_auc, best_model = None, -1.0, None
for name, model in models.items():
    t0 = time.perf_counter()
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    elapsed = time.perf_counter() - t0
    print(f"{name:22s} | AUC: {scores.mean():.4f} +/- {scores.std():.4f} | Time: {elapsed:.2f}s")
    if scores.mean() > best_auc:
        best_name, best_auc, best_model = name, scores.mean(), model

# Step 4: fit best model on all data and save
print(f"\nFitting best model ({best_name}, AUC={best_auc:.4f}) on full dataset...")
best_model.fit(X, y)
os.makedirs("models", exist_ok=True)
joblib.dump({"model": best_model, "columns": list(X.columns)}, "models/churn_model.joblib")
print("Saved models/churn_model.joblib")
