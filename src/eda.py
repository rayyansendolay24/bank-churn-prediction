"""Exploratory data analysis: figures + segment statistics for the report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import age_band
from .plotting import DIVERGING, apply_style, plt, save


def segment_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col)[config.TARGET].agg(["count", "sum", "mean"]).reset_index()
    g.columns = [col, "customers", "churned", "churn_rate"]
    return g


def _bar_panel(ax, tbl, col, overall, title, labels=None):
    x = np.arange(len(tbl))
    ax.bar(x, tbl["churn_rate"] * 100, color=config.BLUE, width=0.6)
    ax.axhline(overall * 100, color=config.INK_2, linestyle=(0, (4, 3)), linewidth=1)
    for xi, v in zip(x, tbl["churn_rate"] * 100):
        ax.text(xi, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color=config.INK_2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels if labels is not None else tbl[col].astype(str))
    ax.set_title(title)
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, max(tbl["churn_rate"].max() * 100 * 1.22, overall * 100 * 1.3))
    ax.grid(axis="x", visible=False)


def run_eda(raw: pd.DataFrame) -> dict:
    """Create EDA figures; return summary statistics used in the report."""
    apply_style()
    y = config.TARGET
    overall = raw[y].mean()
    d = raw.copy()
    d["AgeBand"] = age_band(d["Age"])

    # 1. Class balance -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    counts = raw[y].value_counts().sort_index()
    ax.bar([0, 1], counts.values, color=[config.C_RETAINED, config.C_CHURN], width=0.55)
    for xi, v in zip([0, 1], counts.values):
        ax.text(xi, v + 120, f"{v:,}\n({v / len(raw):.1%})", ha="center", fontsize=9, color=config.INK_2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Retained (0)", "Churned (1)"])
    ax.set_ylabel("Customers")
    ax.set_title("Class balance of the target")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    save(fig, "eda_class_balance.png")

    # 2. Churn rate by segment ----------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    ax = axes.ravel()
    _bar_panel(ax[0], segment_table(d, "Geography"), "Geography", overall, "By geography")
    _bar_panel(ax[1], segment_table(d, "Gender"), "Gender", overall, "By gender")
    _bar_panel(ax[2], segment_table(d, "NumOfProducts"), "NumOfProducts", overall, "By number of products")
    _bar_panel(ax[3], segment_table(d, "IsActiveMember"), "IsActiveMember", overall,
               "By activity status", labels=["Inactive", "Active"])
    _bar_panel(ax[4], segment_table(d, "HasCrCard"), "HasCrCard", overall,
               "By credit-card ownership", labels=["No card", "Has card"])
    order = ["<30", "30-39", "40-49", "50-59", "60+"]
    ab = segment_table(d, "AgeBand").set_index("AgeBand").loc[order].reset_index()
    _bar_panel(ax[5], ab, "AgeBand", overall, "By age band")
    fig.suptitle("Churn rate by customer segment (dashed line = portfolio average)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=config.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "eda_churn_by_segment.png")

    # 3. Age distribution ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.arange(18, 95, 3)
    ax.hist(raw.loc[raw[y] == 0, "Age"], bins=bins, color=config.C_RETAINED, alpha=0.75,
            edgecolor=config.SURFACE, linewidth=1.2, label="Retained", density=True)
    ax.hist(raw.loc[raw[y] == 1, "Age"], bins=bins, color=config.C_CHURN, alpha=0.75,
            edgecolor=config.SURFACE, linewidth=1.2, label="Churned", density=True)
    ax.set_xlabel("Age")
    ax.set_ylabel("Density")
    m1 = raw.loc[raw[y] == 1, "Age"].mean()
    m0 = raw.loc[raw[y] == 0, "Age"].mean()
    ax.set_title(f"Churners skew older (mean age {m1:.1f} vs {m0:.1f})")
    ax.legend()
    ax.grid(axis="x", visible=False)
    save(fig, "eda_age_distribution.png")

    # 4. Balance & credit score ---------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for val, color, lab in [(0, config.C_RETAINED, "Retained"), (1, config.C_CHURN, "Churned")]:
        axes[0].hist(raw.loc[(raw[y] == val) & (raw["Balance"] > 0), "Balance"], bins=35,
                     color=color, alpha=0.75, edgecolor=config.SURFACE, linewidth=1, label=lab, density=True)
        axes[1].hist(raw.loc[raw[y] == val, "CreditScore"], bins=35, color=color, alpha=0.75,
                     edgecolor=config.SURFACE, linewidth=1, label=lab, density=True)
    axes[0].set_title("Balance (non-zero balances only)")
    axes[0].set_xlabel("Balance")
    axes[0].set_ylabel("Density")
    axes[1].set_title("Credit score")
    axes[1].set_xlabel("Credit score")
    axes[0].legend()
    for a in axes:
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "eda_balance_creditscore.png")

    # 5. Correlation heatmap -------------------------------------------------
    num = raw[["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
               "IsActiveMember", "EstimatedSalary", y]]
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right")
    ax.set_yticklabels(corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.55 else config.INK)
    ax.set_title("Correlation matrix (numeric features and target)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "eda_correlation.png")

    # Summary statistics -----------------------------------------------------
    stats = {
        "n_customers": int(len(raw)),
        "n_churned": int(raw[y].sum()),
        "churn_rate": float(overall),
        "segments": {
            "Geography": segment_table(d, "Geography").to_dict("records"),
            "Gender": segment_table(d, "Gender").to_dict("records"),
            "NumOfProducts": segment_table(d, "NumOfProducts").to_dict("records"),
            "IsActiveMember": segment_table(d, "IsActiveMember").to_dict("records"),
            "HasCrCard": segment_table(d, "HasCrCard").to_dict("records"),
            "AgeBand": ab.to_dict("records"),
        },
        "mean_age_churned": float(raw.loc[raw[y] == 1, "Age"].mean()),
        "mean_age_retained": float(raw.loc[raw[y] == 0, "Age"].mean()),
        "mean_balance_churned": float(raw.loc[raw[y] == 1, "Balance"].mean()),
        "mean_balance_retained": float(raw.loc[raw[y] == 0, "Balance"].mean()),
        "zero_balance_share": float((raw["Balance"] == 0).mean()),
        "corr_with_target": {k: float(v) for k, v in corr[y].drop(y).items()},
        "describe": raw.describe().round(2).to_dict(),
    }
    return stats
