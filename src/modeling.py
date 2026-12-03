"""End-to-end training pipeline.

Run via `python train_model.py` (see README). The Streamlit app also calls
`train_and_save()` automatically if no compatible saved model is found.
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config, explain, model_figures
from .eda import run_eda
from .features import FEATURE_COLUMNS, build_features, clean_raw, load_data, risk_tier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # xgboost is optional in the project brief
    HAS_XGB = False

RS = config.RANDOM_STATE


def log(msg: str) -> None:
    print(msg, flush=True)


def _py(o):
    """Recursively convert numpy / pandas objects into plain JSON-safe Python."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_py(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.DataFrame):
        return _py(o.to_dict("records"))
    return o


# --------------------------------------------------------------------------
# Models and search spaces
# --------------------------------------------------------------------------
def get_model_specs(fast: bool) -> dict:
    """name -> (estimator, param_space, search_type, n_iter)."""
    specs = {
        "Logistic Regression": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=3000))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]}, "grid", None),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RS),
            {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [20, 50, 100]}, "grid", None),
        "Random Forest": (
            RandomForestClassifier(random_state=RS, n_jobs=1),
            {"n_estimators": [200, 300, 400], "max_depth": [6, 8, 10, 12],
             "min_samples_leaf": [2, 5, 10, 20], "max_features": ["sqrt", 0.4, 0.6]},
            "random", 3 if fast else 6),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RS),
            {"n_estimators": [100, 150, 200, 300], "learning_rate": [0.03, 0.05, 0.08, 0.1],
             "max_depth": [2, 3, 4], "subsample": [0.7, 0.85, 1.0],
             "min_samples_leaf": [10, 20, 40]},
            "random", 4 if fast else 8),
    }
    if HAS_XGB:
        specs["XGBoost"] = (
            XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=1,
                          random_state=RS, verbosity=0),
            {"n_estimators": [150, 250, 400], "learning_rate": [0.02, 0.04, 0.07, 0.1],
             "max_depth": [2, 3, 4, 5], "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5],
             "reg_lambda": [1, 3, 10]},
            "random", 5 if fast else 12)
    return specs


# --------------------------------------------------------------------------
# Metrics helpers
# --------------------------------------------------------------------------
def evaluate(y_true, proba, thr: float) -> dict:
    pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_threshold(y_true, proba) -> float:
    """Threshold maximising F1, searched on out-of-fold training predictions."""
    grid = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(round(grid[int(np.argmax(scores))], 2))


def threshold_table(y_true, proba) -> pd.DataFrame:
    rows = []
    for t in np.arange(0.10, 0.91, 0.05):
        pred = (proba >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 2),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "flagged_share": float(pred.mean()),
        })
    return pd.DataFrame(rows)


def decile_table(y_true, proba) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    d = d.sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = (np.arange(len(d)) * 10 // len(d)) + 1
    g = d.groupby("decile")["y"].agg(["count", "sum", "mean"]).reset_index()
    g.columns = ["decile", "customers", "churners", "churn_rate"]
    g["lift"] = g["churn_rate"] / d["y"].mean()
    g["cum_churn_captured"] = g["churners"].cumsum() / d["y"].sum()
    return g


def downsample_roc(y_true, proba, n=150) -> dict:
    fpr, tpr, _ = roc_curve(y_true, proba)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).astype(int))
    return {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def train_and_save(fast: bool = False, cv_folds: int = 5) -> dict:
    t0 = time.time()
    warnings.filterwarnings("ignore")
    for d in (config.MODEL_DIR, config.OUTPUT_DIR, config.FIG_DIR, config.REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Data -------------------------------------------------------------
    log("[1/8] Loading and cleaning data")
    full = load_data()
    raw = clean_raw(full)
    ids = full["CustomerId"].values if len(full) == len(raw) and "CustomerId" in full else raw.index.values
    y = raw[config.TARGET]
    X = build_features(raw)
    log(f"      {len(raw):,} customers, {X.shape[1]} model features, churn rate {y.mean():.1%}")

    log("[2/8] Exploratory analysis figures")
    eda_stats = run_eda(raw)

    # 2. Stratified split -------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=RS)
    log(f"      train {len(X_tr):,} (churn {y_tr.mean():.1%}) | test {len(X_te):,} (churn {y_te.mean():.1%})")
    cv = StratifiedKFold(n_splits=3 if fast else cv_folds, shuffle=True, random_state=RS)

    # 3. Train / tune every model ----------------------------------------
    log("[3/8] Training and tuning models (stratified k-fold CV, scoring = ROC-AUC)")
    results, fitted, oof_by_model, test_proba = {}, {}, {}, {}
    for name, (est, space, kind, n_iter) in get_model_specs(fast).items():
        t1 = time.time()
        if kind == "grid":
            search = GridSearchCV(est, space, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
        else:
            search = RandomizedSearchCV(est, space, n_iter=n_iter, scoring="roc_auc", cv=cv,
                                        n_jobs=-1, refit=True, random_state=RS)
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        oof = cross_val_predict(clone(best), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        proba = best.predict_proba(X_te)[:, 1]
        thr = best_threshold(y_tr, oof)
        idx = search.best_index_
        results[name] = {
            "best_params": _py(search.best_params_),
            "cv_auc_mean": float(search.cv_results_["mean_test_score"][idx]),
            "cv_auc_std": float(search.cv_results_["std_test_score"][idx]),
            "threshold": thr,
            "test_at_0.50": evaluate(y_te, proba, 0.5),
            "test_tuned": evaluate(y_te, proba, thr),
            "roc_curve": downsample_roc(y_te, proba),
        }
        fitted[name], oof_by_model[name], test_proba[name] = best, oof, proba
        r = results[name]["test_tuned"]
        log(f"      {name:<20} CV-AUC {results[name]['cv_auc_mean']:.4f}  test-AUC {r['roc_auc']:.4f}  "
            f"F1 {r['f1']:.3f} @thr {thr:.2f}  ({time.time() - t1:.0f}s)")

    # 4. Select best model (by CV AUC: the test set is never used to choose) --
    best_name = max(results, key=lambda k: results[k]["cv_auc_mean"])
    model, thr = fitted[best_name], results[best_name]["threshold"]
    proba_te, oof_tr = test_proba[best_name], oof_by_model[best_name]
    log(f"[4/8] Selected model: {best_name} (threshold {thr:.2f})")

    comp_rows = []
    for n, r in results.items():
        row = {"model": n, "cv_auc_mean": r["cv_auc_mean"], "cv_auc_std": r["cv_auc_std"],
               "threshold": r["threshold"]}
        row.update({k: r["test_tuned"][k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")})
        row.update({f"{k}_at_0.50": r["test_at_0.50"][k] for k in ("accuracy", "precision", "recall", "f1")})
        comp_rows.append(row)
    comparison = pd.DataFrame(comp_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    comparison.to_csv(config.COMPARISON_PATH, index=False)

    # 5. Evaluation artefacts for the chosen model ------------------------
    log("[5/8] Evaluation tables and figures")
    final = evaluate(y_te, proba_te, thr)
    cm = np.array([[final["tn"], final["fp"]], [final["fn"], final["tp"]]])
    thr_tbl = threshold_table(y_te, proba_te)
    dec = decile_table(y_te, proba_te)
    cal_y, cal_x = calibration_curve(y_te, proba_te, n_bins=10, strategy="quantile")
    calibration = {"predicted": cal_x.round(4).tolist(), "observed": cal_y.round(4).tolist()}

    model_figures.plot_roc({n: r["roc_curve"] for n, r in results.items()},
                           {n: r["test_tuned"]["roc_auc"] for n, r in results.items()})
    model_figures.plot_confusion(cm, f"{best_name}: confusion matrix (threshold {thr:.2f})")
    model_figures.plot_threshold(thr_tbl, thr)
    model_figures.plot_calibration(calibration)
    model_figures.plot_model_comparison(comparison)
    model_figures.plot_gains(dec)

    # 6. Explainability ---------------------------------------------------
    log("[6/8] Explainability: importance, SHAP, partial dependence")
    native = explain.native_importance(model)
    perm = explain.permutation_importance_auc(model, X_te, y_te)
    imp = pd.DataFrame({"feature": native.index, "native_importance": native.values}) \
        .merge(perm, on="feature").sort_values("auc_drop_mean", ascending=False)
    imp.to_csv(config.IMPORTANCE_PATH, index=False)
    explain.plot_importance(native, perm)

    shap_top, shap_ok = [], False
    try:
        sample = X_te.sample(n=min(1500, len(X_te)), random_state=RS)
        expl = explain.ShapExplainer(model, X_tr.sample(n=min(300, len(X_tr)), random_state=RS))
        sv = expl.values(sample)
        shap_tbl = explain.shap_importance_table(sv, sample.columns)
        shap_tbl.to_csv(config.SHAP_PATH, index=False)
        explain.plot_shap(sv, sample)
        shap_top = shap_tbl.head(10).to_dict("records")
        shap_ok = True
    except Exception as exc:  # SHAP is valuable but must never break training
        log(f"      SHAP step skipped ({exc}); permutation importance is still available.")
    explain.plot_pdp(model, raw.loc[X_te.index].sample(n=min(1500, len(X_te)), random_state=RS))

    # 7. Robustness: do we need demographics? + group fairness check -------
    log("[7/8] Demographic ablation and group-level checks")
    variants = {
        "All features": [],
        "Without gender": ["Gender_Male"],
        "Without gender & geography": ["Gender_Male", "Geography_Germany", "Geography_Spain"],
        "Behavioural only (no gender, geography, age)": [
            "Gender_Male", "Geography_Germany", "Geography_Spain", "Age", "AgeTenure", "TenureAgeRatio"],
    }
    abl_rows = []
    for label, drop in variants.items():
        cols = [c for c in FEATURE_COLUMNS if c not in drop]
        m = clone(model).fit(X_tr[cols], y_tr)
        abl_rows.append({"variant": label, "n_features": len(cols),
                         "roc_auc": float(roc_auc_score(y_te, m.predict_proba(X_te[cols])[:, 1]))})
    ablation = pd.DataFrame(abl_rows)
    model_figures.plot_ablation(ablation)

    te_raw = raw.loc[X_te.index]
    pred_te = (proba_te >= thr).astype(int)
    fair_rows = []
    for col in ["Gender", "Geography"]:
        for grp in sorted(te_raw[col].unique()):
            m_ = (te_raw[col] == grp).values
            yt, pp, pr = y_te.values[m_], pred_te[m_], proba_te[m_]
            fair_rows.append({
                "attribute": col, "group": grp, "customers": int(m_.sum()),
                "actual_churn_rate": float(yt.mean()), "avg_predicted_probability": float(pr.mean()),
                "flag_rate": float(pp.mean()),
                "recall": float(recall_score(yt, pp, zero_division=0)),
                "precision": float(precision_score(yt, pp, zero_division=0)),
            })
    fairness = pd.DataFrame(fair_rows)

    # 8. Save artefacts ---------------------------------------------------
    log("[8/8] Saving model, scores and metrics")
    te_out = pd.DataFrame({
        "CustomerId": ids[X_te.index], "Exited": y_te.values,
        "ChurnProbability": proba_te.round(4), "ChurnFlag": pred_te,
        "RiskTier": [risk_tier(p, thr) for p in proba_te]})
    te_out.to_csv(config.TEST_PRED_PATH, index=False)

    # Honest score for every customer: out-of-fold for training rows, held-out for test rows.
    scores = raw.copy()
    scores.insert(0, "CustomerId", ids)
    scores["ChurnProbability"] = np.nan
    scores.loc[X_tr.index, "ChurnProbability"] = oof_tr
    scores.loc[X_te.index, "ChurnProbability"] = proba_te
    scores["ChurnProbability"] = scores["ChurnProbability"].round(4)
    scores["ChurnFlag"] = (scores["ChurnProbability"] >= thr).astype(int)
    scores["RiskTier"] = [risk_tier(p, thr) for p in scores["ChurnProbability"]]
    scores["ScoreSource"] = "out_of_fold"
    scores.loc[X_te.index, "ScoreSource"] = "held_out_test"
    scores.to_csv(config.SCORES_PATH, index=False)

    artefact = {
        "model": model, "model_name": best_name, "threshold": thr,
        "feature_columns": FEATURE_COLUMNS,
        "background": X_tr.sample(n=min(300, len(X_tr)), random_state=RS),
        "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(artefact, config.MODEL_PATH)

    metrics = {
        "trained_at": artefact["trained_at"], "versions": artefact["versions"],
        "fast_mode": fast, "cv_folds": cv.get_n_splits(), "features": FEATURE_COLUMNS,
        "split": {"train": int(len(X_tr)), "test": int(len(X_te)),
                  "train_churn_rate": float(y_tr.mean()), "test_churn_rate": float(y_te.mean())},
        "dataset": {k: v for k, v in eda_stats.items() if k != "describe"},
        "models": results, "best_model": best_name, "threshold": thr,
        "test_metrics": final, "test_metrics_at_0.50": results[best_name]["test_at_0.50"],
        "confusion_matrix": cm.tolist(),
        "threshold_table": thr_tbl, "deciles": dec, "calibration": calibration,
        "ablation": ablation, "fairness": fairness,
        "top_native": native.sort_values(ascending=False).head(10).round(4).to_dict(),
        "top_permutation": perm.head(10).to_dict("records"),
        "top_shap": shap_top, "shap_available": shap_ok,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    config.METRICS_PATH.write_text(json.dumps(_py(metrics), indent=2), encoding="utf-8")
    log(f"Done in {time.time() - t0:.0f}s. Best: {best_name} | test ROC-AUC {final['roc_auc']:.4f} | "
        f"precision {final['precision']:.3f} | recall {final['recall']:.3f} | F1 {final['f1']:.3f}")
    return metrics
