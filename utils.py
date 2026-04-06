import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "synthetic_fraud_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR  = os.path.join(BASE_DIR, "plots")

def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["Timestamp"])
    print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df

def save_plot(name):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, name + ".png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
