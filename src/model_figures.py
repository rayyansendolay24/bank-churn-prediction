"""Figures that summarise model performance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .plotting import apply_style, plt, save

MODEL_COLORS = {
    "Logistic Regression": config.SERIES[0],
    "Decision Tree": config.SERIES[1],
    "Random Forest": config.SERIES[2],
    "Gradient Boosting": config.SERIES[3],
    "XGBoost": config.SERIES[6],
}


def plot_roc(roc_curves: dict, aucs: dict) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for name, c in roc_curves.items():
        ax.plot(c["fpr"], c["tpr"], color=MODEL_COLORS.get(name, config.MUTED),
                label=f"{name} (AUC {aucs[name]:.3f})")
    ax.plot([0, 1], [0, 1], color=config.AXIS, linestyle=(0, (4, 3)), linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(loc="lower right")
    save(fig, "roc_curves.png")


def plot_confusion(cm: np.ndarray, title: str) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    ax.grid(False)
    labels = ["Retained", "Churned"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() * 0.5 else config.INK)
    ax.set_title(title)
    save(fig, "confusion_matrix.png")


def plot_threshold(tbl: pd.DataFrame, chosen: float) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(tbl["threshold"], tbl["precision"], color=config.SERIES[0], label="Precision")
    ax.plot(tbl["threshold"], tbl["recall"], color=config.SERIES[1], label="Recall")
    ax.plot(tbl["threshold"], tbl["f1"], color=config.SERIES[2], label="F1-score")
    ax.axvline(chosen, color=config.INK_2, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(chosen + 0.01, 0.04, f"chosen threshold = {chosen:.2f}", fontsize=9, color=config.INK_2)
    ax.set_xlabel("Probability threshold for the churn flag")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision / recall trade-off by threshold")
    ax.legend(loc="center right")
    save(fig, "threshold_tradeoff.png")


def plot_calibration(curve: dict) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], color=config.AXIS, linestyle=(0, (4, 3)), linewidth=1, label="Perfectly calibrated")
    ax.plot(curve["predicted"], curve["observed"], color=config.BLUE, marker="o", markersize=6, label="Model")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration (reliability) curve")
    ax.legend(loc="upper left")
    save(fig, "calibration_curve.png")


def plot_model_comparison(table: pd.DataFrame) -> None:
    apply_style()
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    models = list(table["model"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    width = 0.8 / len(models)
    x = np.arange(len(metrics))
    for i, m in enumerate(models):
        vals = table.loc[table["model"] == m, metrics].values[0]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width=width * 0.88,
               color=MODEL_COLORS.get(m, config.MUTED), label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (test set, tuned threshold)")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    save(fig, "model_comparison.png")


def plot_ablation(abl: pd.DataFrame) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    a = abl.iloc[::-1]
    ax.barh(a["variant"], a["roc_auc"], color=config.BLUE, height=0.6)
    for y, v in enumerate(a["roc_auc"]):
        ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=9, color=config.INK_2)
    lo = max(0.5, a["roc_auc"].min() - 0.05)
    ax.set_xlim(lo, min(1.0, a["roc_auc"].max() + 0.04))
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("Does the model need demographics? (same hyper-parameters)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "demographic_ablation.png")


def plot_gains(deciles: pd.DataFrame) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    x = np.arange(0, len(deciles) + 1) * 10
    y = np.concatenate([[0], deciles["cum_churn_captured"].values * 100])
    ax.plot(x, y, color=config.BLUE, marker="o", markersize=5, label="Model-ranked customers")
    ax.plot([0, 100], [0, 100], color=config.AXIS, linestyle=(0, (4, 3)), linewidth=1, label="Random targeting")
    ax.set_xlabel("% of customers contacted (highest risk first)")
    ax.set_ylabel("% of all churners reached")
    ax.set_title("Cumulative gains: value of risk-ranked outreach")
    ax.legend(loc="lower right")
    save(fig, "cumulative_gains.png")
