"""
3_train.py - Model Training & Comparison
Run: python 3_train.py
"""

import pandas as pd
import os
import joblib
from sklearn.linear_model  import LogisticRegression
from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
from utils import MODELS_DIR, save_plot

X_train = pd.read_csv(os.path.join(MODELS_DIR, "X_train.csv"))
y_train = pd.read_csv(os.path.join(MODELS_DIR, "y_train.csv")).squeeze()

# Try importing XGBoost, fall back to GradientBoosting if not installed
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric="logloss"   # ✅ removed deprecated parameter
    )
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    xgb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    print("XGBoost not found, using GradientBoosting instead.")

models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"       : DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost"             : xgb,
}

# --- Cross validation ---
cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print(f"\n{'Model':<22} {'ROC-AUC':>10} {'F1':>10}")
print("-" * 45)
for name, model in models.items():
    auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    f1  = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
    results[name] = auc
    print(f"{name:<22} {auc:>10.4f} {f1:>10.4f}")

# --- Plot comparison ---
plt.bar(results.keys(), results.values(), color="steelblue")
plt.title("Model ROC-AUC Comparison (5-Fold CV)")
plt.ylabel("ROC-AUC")
plt.xticks(rotation=15)
plt.ylim(0.8, 1.01)
save_plot("5_model_comparison")

# --- Train best model on full training data ---
best_name  = max(results, key=results.get)
best_model = models[best_name]
best_model.fit(X_train, y_train)

joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
print(f"\nBest model: {best_name} (AUC={results[best_name]:.4f})")
print("Saved to models/best_model.pkl")
print("Next: python 4_evaluate.py")