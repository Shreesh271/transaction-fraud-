"""
2_preprocessing.py - Feature Engineering & Preprocessing
Run: python 2_preprocessing.py
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from utils import load_data, MODELS_DIR

os.makedirs(MODELS_DIR, exist_ok=True)
df = load_data()

# --- Feature engineering ---
df["hour"]     = df["Timestamp"].dt.hour
df["is_night"] = df["hour"].apply(lambda h: 1 if (h >= 23 or h <= 5) else 0)
df["log_amount"]    = np.log1p(df["Transaction_Amount"])
df["amount_vs_avg"] = df["Transaction_Amount"] / (df["Avg_Transaction_Amount_7d"] + 1e-9)

# ❌ REMOVE this (uses Risk_Score → leakage)
# df["risk_x_failed"] = df["Risk_Score"] * df["Failed_Transaction_Count_7d"]

# --- Encode categoricals ---
cat_cols = ["Transaction_Type", "Device_Type", "Location",
            "Merchant_Category", "Card_Type", "Authentication_Method"]

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    encoders[col] = le

joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))

# --- Split features and target ---
drop = [
    "Transaction_ID", "User_ID", "Timestamp",
    "Fraud_Label",
    "Risk_Score"   # 🔥 KEY CHANGE (remove strong leakage feature)
] + cat_cols

X = df.drop(columns=drop)
y = df["Fraud_Label"]

print("Features:", X.columns.tolist())
print("Shape:", X.shape)

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# --- Scale ---
scaler = StandardScaler()

X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
X_test  = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

# --- Save ---
X_train.to_csv(os.path.join(MODELS_DIR, "X_train.csv"), index=False)
X_test.to_csv(os.path.join(MODELS_DIR, "X_test.csv"), index=False)

y_train.to_csv(os.path.join(MODELS_DIR, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(MODELS_DIR, "y_test.csv"), index=False)

with open(os.path.join(MODELS_DIR, "features.txt"), "w") as f:
    f.write("\n".join(X.columns.tolist()))

print("Saved to models/")
print("Next: python 3_train.py")