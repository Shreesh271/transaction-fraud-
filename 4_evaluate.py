"""
4_evaluate.py - Model Evaluation
Run: python 4_evaluate.py
"""

import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from utils import MODELS_DIR, save_plot, load_data

# --- Load model and TEST data ---
model  = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
X_test = pd.read_csv(os.path.join(MODELS_DIR, "X_test.csv"))
y_test = pd.read_csv(os.path.join(MODELS_DIR, "y_test.csv")).squeeze()

# --- Predictions ---
y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]
roc_auc     = roc_auc_score(y_test, y_pred_prob)

# --- Classification report ---
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
print(f"ROC-AUC: {roc_auc:.4f}")

# --- Confusion matrix ---
ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
                                        display_labels=["Legit", "Fraud"])
plt.title("Confusion Matrix")
save_plot("6_confusion_matrix")

# --- ROC curve ---
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1],"k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
save_plot("7_roc_curve")

# --- Feature importance ---
if hasattr(model, "feature_importances_"):
    feat = pd.Series(model.feature_importances_, index=X_test.columns).sort_values()
    feat.plot(kind="barh")
    plt.title("Feature Importance")
    plt.tight_layout()
    save_plot("8_feature_importance")

# --- Business impact (FIXED) ---
df = load_data()
df_test = df.iloc[y_test.index]   # align original rows with test set

amounts = df_test["Transaction_Amount"].values

TP = (y_test.values==1) & (y_pred==1)
FP = (y_test.values==0) & (y_pred==1)
FN = (y_test.values==1) & (y_pred==0)

revenue = amounts[TP].sum()*0.25 + amounts[FP].sum()*0.05 - amounts[FN].sum()

print(f"\nBusiness Impact:")
print(f"  Fraud caught : {TP.sum()}")
print(f"  Missed fraud : {FN.sum()}")
print(f"  Net revenue  : ${revenue:,.2f}")

print("\nDone. Check plots/ folder.")