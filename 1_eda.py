"""
1_eda.py - Exploratory Data Analysis (Interactive GUI)
Run: python 1_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from utils import load_data

df = load_data()

# Add hour column for time analysis
df["hour"] = df["Timestamp"].dt.hour

# ── All plots defined as functions ───────────────────────────────────────────

def plot_overview():
    fig = plt.figure(figsize=(14, 5))
    fig.suptitle("1. Dataset Overview", fontsize=14, fontweight="bold")

    gs = gridspec.GridSpec(1, 3, figure=fig)

    # Class distribution
    ax1 = fig.add_subplot(gs[0])
    counts = df["Fraud_Label"].value_counts()
    ax1.bar(["Legitimate", "Fraud"], counts.values, color=["green", "red"])
    ax1.set_title("Fraud vs Legitimate")
    ax1.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax1.text(i, v + 100, f"{v:,}", ha="center", fontweight="bold")

    # Fraud rate by transaction type
    ax2 = fig.add_subplot(gs[1])
    rates = df.groupby("Transaction_Type")["Fraud_Label"].mean() * 100
    ax2.bar(rates.index, rates.values, color="steelblue")
    ax2.set_title("Fraud Rate by Transaction Type")
    ax2.set_ylabel("Fraud Rate (%)")
    ax2.tick_params(axis="x", rotation=15)

    # Fraud rate by device
    ax3 = fig.add_subplot(gs[2])
    rates2 = df.groupby("Device_Type")["Fraud_Label"].mean() * 100
    ax3.bar(rates2.index, rates2.values, color="darkorange")
    ax3.set_title("Fraud Rate by Device Type")
    ax3.set_ylabel("Fraud Rate (%)")

    plt.tight_layout()


def plot_amounts():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("2. Transaction Amount Analysis", fontsize=14, fontweight="bold")

    # Amount distribution: fraud vs legit
    for label, color, name in zip([0, 1], ["green", "red"], ["Legitimate", "Fraud"]):
        axes[0].hist(df[df["Fraud_Label"] == label]["Transaction_Amount"],
                     bins=50, alpha=0.6, color=color, label=name)
    axes[0].set_title("Amount Distribution — Fraud vs Legitimate")
    axes[0].set_xlabel("Amount ($)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # Average amount by transaction type
    avg = df.groupby("Transaction_Type")["Transaction_Amount"].mean().sort_values()
    axes[1].barh(avg.index, avg.values, color="steelblue")
    axes[1].set_title("Avg Transaction Amount by Type")
    axes[1].set_xlabel("Amount ($)")

    plt.tight_layout()


def plot_risk_signals():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("3. Top Fraud Signals", fontsize=14, fontweight="bold")

    # Risk score by fraud label
    for label, color, name in zip([0, 1], ["green", "red"], ["Legitimate", "Fraud"]):
        axes[0].hist(df[df["Fraud_Label"] == label]["Risk_Score"],
                     bins=40, alpha=0.6, color=color, label=name)
    axes[0].set_title("Risk Score Distribution")
    axes[0].set_xlabel("Risk Score")
    axes[0].legend()

    # Failed transactions by fraud label
    avg_failed = df.groupby("Fraud_Label")["Failed_Transaction_Count_7d"].mean()
    axes[1].bar(["Legitimate", "Fraud"], avg_failed.values, color=["green", "red"])
    axes[1].set_title("Avg Failed Transactions (7d) by Class")
    axes[1].set_ylabel("Avg Count")

    plt.tight_layout()


def plot_time():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("4. Time-Based Patterns", fontsize=14, fontweight="bold")

    # Fraud rate by hour
    hourly = df.groupby("hour")["Fraud_Label"].mean() * 100
    axes[0].plot(hourly.index, hourly.values, marker="o", color="red")
    axes[0].set_title("Fraud Rate by Hour of Day")
    axes[0].set_xlabel("Hour (0 = midnight)")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].set_xticks(range(0, 24, 2))

    # Fraud rate: weekend vs weekday
    rates = df.groupby("Is_Weekend")["Fraud_Label"].mean() * 100
    axes[1].bar(["Weekday", "Weekend"], rates.values, color=["steelblue", "darkorange"])
    axes[1].set_title("Fraud Rate: Weekday vs Weekend")
    axes[1].set_ylabel("Fraud Rate (%)")

    plt.tight_layout()


def plot_correlation():
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.suptitle("5. Correlation Heatmap", fontsize=14, fontweight="bold")

    corr = df.select_dtypes(include=np.number).corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, linewidths=0.5)
    plt.tight_layout()


def plot_location():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("6. Location & Auth Method Analysis", fontsize=14, fontweight="bold")

    # Fraud rate by location
    loc = df.groupby("Location")["Fraud_Label"].mean() * 100
    axes[0].bar(loc.index, loc.values, color="steelblue")
    axes[0].set_title("Fraud Rate by Location")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].tick_params(axis="x", rotation=15)

    # Fraud rate by authentication method
    auth = df.groupby("Authentication_Method")["Fraud_Label"].mean() * 100
    axes[1].bar(auth.index, auth.values, color="darkorange")
    axes[1].set_title("Fraud Rate by Auth Method")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()


# ── GUI Navigation ────────────────────────────────────────────────────────────

plots = [
    ("Overview",       plot_overview),
    ("Amounts",        plot_amounts),
    ("Risk Signals",   plot_risk_signals),
    ("Time Patterns",  plot_time),
    ("Correlation",    plot_correlation),
    ("Location/Auth",  plot_location),
]

current = [0]   # using list so inner functions can modify it

def show_plot(index):
    plt.close("all")
    plots[index][1]()   # call the plot function

    fig = plt.gcf()
    fig.canvas.manager.set_window_title(f"EDA — {plots[index][0]} ({index+1}/{len(plots)})")

    # Add Prev / Next buttons
    ax_prev = fig.add_axes([0.35, 0.01, 0.12, 0.05])
    ax_next = fig.add_axes([0.53, 0.01, 0.12, 0.05])

    from matplotlib.widgets import Button
    btn_prev = Button(ax_prev, "◀ Prev")
    btn_next = Button(ax_next, "Next ▶")

    def on_prev(event):
        current[0] = (current[0] - 1) % len(plots)
        show_plot(current[0])

    def on_next(event):
        current[0] = (current[0] + 1) % len(plots)
        show_plot(current[0])

    btn_prev.on_clicked(on_prev)
    btn_next.on_clicked(on_next)

    # Keep button references alive (prevents garbage collection)
    fig._btn_prev = btn_prev
    fig._btn_next = btn_next

    plt.subplots_adjust(bottom=0.12)
    plt.show(block=True)


print("\nOpening EDA GUI...")
print("Use the Prev / Next buttons to navigate between charts.\n")
show_plot(0)
