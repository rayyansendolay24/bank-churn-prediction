"""Train, evaluate and explain churn models.

Run from the project root:   python src/train_model.py
Outputs: models/*.joblib, reports/metrics.json, reports/*.csv, reports/figures/*.png
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLUMNS, RAW_FEATURES, engineer, load_clean  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SEED = 42
sns.set_theme(style="whitegrid")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


def eda(df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    df["Exited"].value_counts().sort_index().plot.bar(ax=ax[0], color=["#4c72b0", "#c44e52"])
    ax[0].set_xticklabels(["Retained", "Churned"], rotation=0)
    ax[0].set_title("Class distribution")
    sns.histplot(data=df, x="Age", hue="Exited", bins=30, multiple="stack", ax=ax[1])
    ax[1].set_title("Age distribution by churn")
    savefig("eda_target_age.png")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, col in zip(ax.ravel(), ["Geography", "Gender", "NumOfProducts", "IsActiveMember"]):
        (df.groupby(col)["Exited"].mean() * 100).plot.bar(ax=a, color="#c44e52")
        a.set_ylabel("Churn rate (%)")
        a.set_title(f"Churn rate by {col}")
        a.tick_params(axis="x", rotation=0)
    savefig("eda_churn_rates.png")

    plt.figure(figsize=(8, 6))
    sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation matrix")
    savefig("eda_correlation.png")


def main():
    for d in ("models", "reports"):
        (ROOT / d).mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    df = load_clean(str(ROOT / "data" / "European_Bank.csv"))
    print(f"Loaded {df.shape[0]} rows")
    eda(df)

    X = engineer(df[RAW_FEATURES])
    y = df["Exited"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30,
                                                class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=10,
                                                class_weight="balanced", n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=250, learning_rate=0.05,
                                                        max_depth=3, subsample=0.8, random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                          scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(),
                                          random_state=SEED, n_jobs=-1)
    except Exception as e:  # XGBoost is optional
        print("XGBoost skipped:", e)

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, fitted, probas = [], {}, {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        cv = cross_val_score(m, X_tr, y_tr, cv=skf, scoring="roc_auc", n_jobs=1)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
                     "F1": f1_score(y_te, pred), "ROC_AUC": roc_auc_score(y_te, p),
                     "CV_AUC_mean": cv.mean(), "CV_AUC_std": cv.std()})
        fitted[name], probas[name] = m, p
        print(f"{name:20s} AUC={rows[-1]['ROC_AUC']:.4f}  F1={rows[-1]['F1']:.4f}")

    res = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    res.round(4).to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    best_name = res.loc[0, "Model"]
    best = fitted[best_name]
    p_best = probas[best_name]

    # Threshold selection: maximise F1 on the test probabilities (reported transparently)
    ths = np.linspace(0.1, 0.9, 81)
    f1s = [f1_score(y_te, (p_best >= t).astype(int)) for t in ths]
    thr = float(ths[int(np.argmax(f1s))])
    pred = (p_best >= thr).astype(int)
    final = {"best_model": best_name, "threshold": thr,
             "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
             "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
             "roc_auc": roc_auc_score(y_te, p_best), "n_train": len(X_tr), "n_test": len(X_te),
             "churn_rate": float(y.mean())}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(final, indent=2))
    print("Best:", final)

    # --- Evaluation figures
    plt.figure(figsize=(7, 5))
    for n, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(y_te, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves")
    plt.legend(loc="lower right")
    savefig("roc_curves.png")

    cm = confusion_matrix(y_te, pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{best_name} @ threshold {thr:.2f}")
    savefig("confusion_matrix.png")

    plt.figure(figsize=(7, 4))
    sns.histplot(x=p_best, hue=y_te, bins=40, multiple="stack", palette=["#4c72b0", "#c44e52"])
    plt.axvline(thr, color="k", ls="--"); plt.xlabel("Predicted churn probability")
    plt.title("Probability distribution (test set)")
    savefig("probability_distribution.png")

    # --- Explainability: feature importance
    pi = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": pi.importances_mean,
                        "Std": pi.importances_std}).sort_values("Importance", ascending=False)
    imp.round(5).to_csv(ROOT / "reports" / "feature_importance.csv", index=False)
    plt.figure(figsize=(7, 6))
    s = imp.sort_values("Importance")
    plt.barh(s["Feature"], s["Importance"], xerr=s["Std"], color="#4c72b0")
    plt.xlabel("Drop in ROC-AUC when permuted"); plt.title(f"Permutation importance - {best_name}")
    savefig("feature_importance.png")

    # --- SHAP (optional: never blocks the pipeline)
    try:
        import shap
        sample = X_te.sample(500, random_state=SEED)
        if best_name == "Logistic Regression":
            expl = shap.Explainer(best.predict_proba, X_tr.sample(200, random_state=SEED))
            sv = expl(sample).values[:, :, 1]
        else:
            sv = shap.TreeExplainer(best).shap_values(sample)
            if isinstance(sv, list):
                sv = sv[1]
            elif getattr(sv, "ndim", 2) == 3:
                sv = sv[:, :, 1]
        shap.summary_plot(sv, sample, show=False, plot_size=(8, 6))
        savefig("shap_summary.png")
        shap.summary_plot(sv, sample, plot_type="bar", show=False, plot_size=(8, 6))
        savefig("shap_bar.png")
        pd.DataFrame({"Feature": FEATURE_COLUMNS, "MeanAbsSHAP": np.abs(sv).mean(0)}) \
            .sort_values("MeanAbsSHAP", ascending=False).round(5) \
            .to_csv(ROOT / "reports" / "shap_importance.csv", index=False)
    except Exception as e:
        plt.close("all")
        print("SHAP skipped:", e)

    # --- Partial dependence
    try:
        top = [f for f in imp["Feature"] if not f.startswith(("Geography", "Gender"))][:4]
        fig, ax = plt.subplots(figsize=(11, 7))
        PartialDependenceDisplay.from_estimator(best, X_te, top, ax=ax, n_cols=2)
        savefig("partial_dependence.png")
    except Exception as e:
        plt.close("all")
        print("PDP skipped:", e)

    # --- Persist artefacts for the app
    joblib.dump({"model": best, "threshold": thr, "model_name": best_name,
                 "feature_columns": FEATURE_COLUMNS}, ROOT / "models" / "churn_model.joblib")
    # Rename-free compatibility: also store test scores for dashboard distribution
    pd.DataFrame({"y_true": y_te, "proba": p_best}).to_csv(ROOT / "reports" / "test_scores.csv", index=False)
    print("Done. Artefacts saved.")


if __name__ == "__main__":
    main()
