"""Model explainability: feature importance, SHAP values and partial dependence.

Everything here works on the *fitted model* and the engineered feature matrix,
except partial dependence, which is computed on the RAW customer inputs so that
derived features (e.g. Age x Tenure) move together with the feature being varied.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_COLUMNS, PRETTY, build_features
from .plotting import DIVERGING, apply_style, plt, save


# --------------------------------------------------------------------------
# Native + permutation importance
# --------------------------------------------------------------------------
def _final_estimator(model):
    return model.steps[-1][1] if hasattr(model, "steps") else model


def native_importance(model, columns=FEATURE_COLUMNS) -> pd.Series:
    est = _final_estimator(model)
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        vals = np.abs(np.ravel(est.coef_))
    else:
        vals = np.zeros(len(columns))
    s = pd.Series(vals, index=columns)
    total = s.sum()
    return s / total if total > 0 else s


def permutation_importance_auc(model, X, y, n_repeats=8, seed=config.RANDOM_STATE) -> pd.DataFrame:
    """Drop in ROC-AUC when a feature is shuffled (model-agnostic)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"feature": col, "auc_drop_mean": float(np.mean(drops)),
                     "auc_drop_std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------
def _positive_class(sv):
    """Normalise the many shapes SHAP returns for binary classifiers."""
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return sv


class ShapExplainer:
    """Thin wrapper giving log-odds SHAP values for tree models and logistic regression."""

    def __init__(self, model, background: pd.DataFrame):
        self.model = model
        self.est = _final_estimator(model)
        self.kind = "linear" if hasattr(self.est, "coef_") else "tree"
        if self.kind == "tree":
            import shap

            self.explainer = shap.TreeExplainer(self.est)
        else:
            self.scaler = model.steps[0][1]
            self.explainer = None

    def values(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "linear":
            Z = self.scaler.transform(X)
            return Z * np.ravel(self.est.coef_)  # exact for independent standardised features
        sv = self.explainer.shap_values(X, check_additivity=False) \
            if self._accepts_check() else self.explainer.shap_values(X)
        return _positive_class(sv)

    def _accepts_check(self) -> bool:
        import inspect

        try:
            return "check_additivity" in inspect.signature(self.explainer.shap_values).parameters
        except (TypeError, ValueError):
            return False


def shap_importance_table(shap_values: np.ndarray, columns=FEATURE_COLUMNS) -> pd.DataFrame:
    df = pd.DataFrame({"feature": list(columns),
                       "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def local_contributions(explainer: ShapExplainer, x_row: pd.DataFrame) -> pd.Series:
    vals = explainer.values(x_row)[0]
    return pd.Series(vals, index=x_row.columns)


# --------------------------------------------------------------------------
# Partial dependence on RAW inputs
# --------------------------------------------------------------------------
NUMERIC_PDP = ["Age", "Balance", "NumOfProducts", "Tenure", "CreditScore", "EstimatedSalary"]
BINARY_PDP = ["IsActiveMember", "HasCrCard"]
CATEGORICAL_PDP = ["Geography", "Gender"]
PDP_FEATURES = NUMERIC_PDP + BINARY_PDP + CATEGORICAL_PDP


def default_grid(feature: str, raw: pd.DataFrame, points: int = 25):
    if feature == "Geography":
        return list(config.GEOGRAPHIES)
    if feature == "Gender":
        return list(config.GENDERS)
    if feature in BINARY_PDP:
        return [0, 1]
    if feature in ("NumOfProducts", "Tenure"):
        return list(range(int(raw[feature].min()), int(raw[feature].max()) + 1))
    lo, hi = raw[feature].quantile(0.01), raw[feature].quantile(0.99)
    return list(np.linspace(lo, hi, points))


def pdp_raw(model, raw_sample: pd.DataFrame, feature: str, grid) -> pd.DataFrame:
    """Average predicted churn probability when `feature` is forced to each grid value."""
    out = []
    for v in grid:
        d = raw_sample.copy()
        d[feature] = v
        p = model.predict_proba(build_features(d))[:, 1]
        out.append({"value": v, "avg_probability": float(p.mean())})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_importance(native: pd.Series, perm: pd.DataFrame, top: int = 12) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    n = native.sort_values(ascending=True).tail(top)
    axes[0].barh([PRETTY.get(i, i) for i in n.index], n.values * 100, color=config.BLUE, height=0.65)
    axes[0].set_title("Model-native importance")
    axes[0].set_xlabel("Share of total importance (%)")
    axes[0].grid(axis="y", visible=False)
    p = perm.head(top).iloc[::-1]
    axes[1].barh([PRETTY.get(i, i) for i in p["feature"]], p["auc_drop_mean"], color=config.BLUE,
                 height=0.65, xerr=p["auc_drop_std"], error_kw={"ecolor": config.MUTED, "lw": 1})
    axes[1].set_title("Permutation importance (test set)")
    axes[1].set_xlabel("Drop in ROC-AUC when feature is shuffled")
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "feature_importance.png")


def plot_shap(shap_values: np.ndarray, X_sample: pd.DataFrame) -> None:
    apply_style()
    tbl = shap_importance_table(shap_values, X_sample.columns).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh([PRETTY.get(f, f) for f in tbl["feature"]], tbl["mean_abs_shap"], color=config.BLUE, height=0.65)
    ax.set_xlabel("Mean |SHAP value| (impact on churn log-odds)")
    ax.set_title("Global SHAP importance")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "shap_bar.png")

    try:  # beeswarm via the shap library (cosmetic: failure must never stop training)
        import shap

        apply_style()
        Xd = X_sample.rename(columns=PRETTY)
        shap.summary_plot(shap_values, Xd, show=False, max_display=12, cmap=DIVERGING, plot_size=(9, 6))
        fig = plt.gcf()
        fig.axes[0].set_title("SHAP summary: how each feature pushes churn risk", loc="left")
        save(fig, "shap_summary.png")
    except Exception as exc:  # pragma: no cover
        print(f"  (SHAP beeswarm skipped: {exc})")
        plt.close("all")


def plot_pdp(model, raw_sample: pd.DataFrame) -> None:
    apply_style()
    feats = ["Age", "NumOfProducts", "Balance", "Tenure", "CreditScore", "IsActiveMember",
             "Geography", "Gender"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, f in zip(axes.ravel(), feats):
        grid = default_grid(f, raw_sample)
        res = pdp_raw(model, raw_sample, f, grid)
        if f in ("Geography", "Gender", "IsActiveMember"):
            labels = [str(v) for v in res["value"]]
            if f == "IsActiveMember":
                labels = ["Inactive", "Active"]
            ax.bar(range(len(res)), res["avg_probability"] * 100, color=config.BLUE, width=0.55)
            ax.set_xticks(range(len(res)))
            ax.set_xticklabels(labels)
            ax.grid(axis="x", visible=False)
        elif f == "NumOfProducts":
            ax.plot(res["value"], res["avg_probability"] * 100, color=config.BLUE, marker="o", markersize=7)
            ax.set_xticks(res["value"])
        else:
            ax.plot(res["value"], res["avg_probability"] * 100, color=config.BLUE)
        ax.set_title(PRETTY.get(f, f))
        ax.set_ylabel("Avg churn probability (%)")
        ax.set_ylim(bottom=0)
    fig.suptitle("Partial dependence: average predicted churn probability as one input changes",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "partial_dependence.png")
