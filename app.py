"""
app.py - Fraud Detection Web App (Streamlit)
Run: streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_PATH  = os.path.join(os.path.dirname(__file__), "data", "synthetic_fraud_dataset.csv")

st.title("Fraud Detection App")
page = st.sidebar.radio("Go to", ["Dashboard", "Predict", "Model Report"])

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])

@st.cache_resource
def load_model():
    model    = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler   = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    features = open(os.path.join(MODELS_DIR, "features.txt")).read().splitlines()
    return model, scaler, encoders, features

# ── DASHBOARD ────────────────────────────────────────────────────────────────
if page == "Dashboard":
    df = load_data()

    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", f"{len(df):,}")
    col2.metric("Fraud Cases",        f"{df['Fraud_Label'].sum():,}")
    col3.metric("Fraud Rate",         f"{df['Fraud_Label'].mean()*100:.1f}%")

    st.subheader("Fraud vs Legitimate")
    st.bar_chart(df["Fraud_Label"].value_counts().rename({0:"Legitimate", 1:"Fraud"}))

    st.subheader("Fraud Rate by Transaction Type")
    st.bar_chart(df.groupby("Transaction_Type")["Fraud_Label"].mean())

    st.subheader("Fraud Rate by Device Type")
    st.bar_chart(df.groupby("Device_Type")["Fraud_Label"].mean())

    st.subheader("Sample Data")
    st.dataframe(df.head(10))


# ── PREDICT ──────────────────────────────────────────────────────────────────
elif page == "Predict":
    model, scaler, encoders, features = load_model()

    st.subheader("Enter Transaction Details")

    amount      = st.number_input("Transaction Amount ($)", value=150.0)
    risk_score  = st.slider("Risk Score (0 = safe, 1 = risky)", 0.0, 1.0, 0.3)
    failed_txns = st.number_input("Failed Transactions in last 7 days", value=0, step=1)
    txn_type    = st.selectbox("Transaction Type", encoders["Transaction_Type"].classes_)
    ip_flag     = st.checkbox("IP Address Flagged?")

    if st.button("Predict"):
        # Fill remaining features with neutral/average defaults
        avg_amt_7d = amount   # assume current amount ≈ average
        row = {
            "Transaction_Amount"          : amount,
            "Account_Balance"             : 50000.0,
            "IP_Address_Flag"             : int(ip_flag),
            "Previous_Fraudulent_Activity": 0,
            "Daily_Transaction_Count"     : 3,
            "Avg_Transaction_Amount_7d"   : avg_amt_7d,
            "Failed_Transaction_Count_7d" : failed_txns,
            "Card_Age"                    : 24,
            "Transaction_Distance"        : 10.0,
            "Risk_Score"                  : risk_score,
            "Is_Weekend"                  : 0,
            "hour"                        : 14,
            "is_night"                    : 0,
            "log_amount"                  : np.log1p(amount),
            "amount_vs_avg"               : 1.0,
            "risk_x_failed"               : risk_score * failed_txns,
            "Transaction_Type_enc"        : encoders["Transaction_Type"].transform([txn_type])[0],
            "Device_Type_enc"             : encoders["Device_Type"].transform(["Mobile"])[0],
            "Location_enc"                : encoders["Location"].transform(["New York"])[0],
            "Merchant_Category_enc"       : encoders["Merchant_Category"].transform(["Groceries"])[0],
            "Card_Type_enc"               : encoders["Card_Type"].transform(["Visa"])[0],
            "Authentication_Method_enc"   : encoders["Authentication_Method"].transform(["PIN"])[0],
        }

        X_input  = pd.DataFrame([row])[features]
        X_scaled = scaler.transform(X_input)
        pred     = model.predict(X_scaled)[0]
        prob     = model.predict_proba(X_scaled)[0][1]

        st.divider()
        if pred == 1:
            st.error(f"FRAUD DETECTED — {prob*100:.1f}% probability")
        else:
            st.success(f"LEGITIMATE — {prob*100:.1f}% fraud probability")
        st.progress(float(prob))


# ── MODEL REPORT ─────────────────────────────────────────────────────────────
elif page == "Model Report":
    model, scaler, encoders, features = load_model()

    X_test = pd.read_csv(os.path.join(MODELS_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(MODELS_DIR, "y_test.csv")).squeeze()

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    roc_auc     = roc_auc_score(y_test, y_pred_prob)

    st.subheader("Metrics")
    col1, col2 = st.columns(2)
    col1.metric("ROC-AUC", f"{roc_auc:.4f}")
    col2.metric("Model",   type(model).__name__)

    st.subheader("Classification Report")
    report = pd.DataFrame(
        classification_report(y_test, y_pred,
                              target_names=["Legit", "Fraud"],
                              output_dict=True)
    ).T.round(3)
    st.dataframe(report)

    st.subheader("Confusion Matrix")
    cm = pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=["Actual Legit", "Actual Fraud"],
        columns=["Pred Legit",  "Pred Fraud"]
    )
    st.dataframe(cm)

    if hasattr(model, "feature_importances_"):
        st.subheader("Top 10 Features")
        imp = pd.Series(model.feature_importances_, index=X_test.columns)
        st.bar_chart(imp.sort_values(ascending=False).head(10))
