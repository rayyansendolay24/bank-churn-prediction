"""Streamlit dashboard: Bank Customer Churn Risk Scoring.
Run from the project root:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import engineer  # noqa: E402

st.set_page_config(page_title="Bank Churn Risk", page_icon="🏦", layout="wide")


@st.cache_resource
def load_artifacts():
    art = joblib.load(ROOT / "models" / "churn_model.joblib")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return art, metrics


@st.cache_data
def load_csv(name):
    return pd.read_csv(ROOT / "reports" / name)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "European_Bank.csv")


if not (ROOT / "models" / "churn_model.joblib").exists():
    st.error("Model not found. Run `python src/train_model.py` first.")
    st.stop()

art, metrics = load_artifacts()
model, THR = art["model"], art["threshold"]


def score(row: dict) -> float:
    return float(model.predict_proba(engineer(pd.DataFrame([row])))[0, 1])


def risk_band(p):
    return ("Low", "#2e8b57") if p < 0.2 else ("Medium", "#e6a817") if p < THR else ("High", "#c0392b")


def gauge(p, title="Churn probability"):
    band, color = risk_band(p)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": f"{title} ({band} risk)"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "threshold": {"line": {"color": "black", "width": 3}, "value": THR * 100}}))
    fig.update_layout(height=260, margin=dict(t=60, b=10, l=20, r=20))
    return fig


st.title("🏦 Bank Customer Churn - Predictive Risk Scoring")
st.caption(f"Model: **{art['model_name']}** | decision threshold **{THR:.2f}** | "
           f"test ROC-AUC **{metrics['roc_auc']:.3f}**")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🎯 Risk Calculator", "🔀 What-if Simulator", "📊 Probability Distribution",
     "🧠 Feature Importance", "📈 Model Performance"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        geo = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 18, 92, 40)
        credit = st.slider("Credit score", 300, 850, 650)
    with c2:
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Balance (€)", 0.0, 300000.0, 75000.0, step=1000.0)
        salary = st.number_input("Estimated salary (€)", 0.0, 250000.0, 100000.0, step=1000.0)
    with c3:
        prods = st.slider("Number of products", 1, 4, 2)
        card = st.checkbox("Has credit card", True)
        active = st.checkbox("Active member", True)

    cust = dict(CreditScore=credit, Geography=geo, Gender=gender, Age=age, Tenure=tenure,
                Balance=balance, NumOfProducts=prods, HasCrCard=int(card),
                IsActiveMember=int(active), EstimatedSalary=salary)
    p = score(cust)
    g, info = st.columns([1, 1])
    g.plotly_chart(gauge(p), width="stretch")
    with info:
        st.metric("Churn probability", f"{p:.1%}")
        flag = p >= THR
        st.metric("Churn flag (threshold-based)", "⚠️ WILL LIKELY CHURN" if flag else "✅ Likely to stay")
        st.write("**Suggested action:** " + (
            "Prioritise for retention outreach (personal call, tailored offer)." if flag else
            "Standard engagement; monitor." if p < 0.2 else "Light-touch nurture campaign; watch activity."))

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.write("Adjust the **scenario** values and compare against the baseline customer from the first tab.")
    s1, s2, s3 = st.columns(3)
    new_prods = s1.slider("Scenario: number of products", 1, 4, prods, key="sp")
    new_active = s2.selectbox("Scenario: active member", [0, 1], index=int(active),
                              format_func=lambda v: "Yes" if v else "No", key="sa")
    new_bal = s3.number_input("Scenario: balance (€)", 0.0, 300000.0, float(balance), step=1000.0, key="sb")
    scen = {**cust, "NumOfProducts": new_prods, "IsActiveMember": int(new_active), "Balance": new_bal}
    p2 = score(scen)
    a, b, c = st.columns(3)
    a.metric("Baseline", f"{p:.1%}")
    b.metric("Scenario", f"{p2:.1%}", f"{(p2 - p) * 100:+.1f} pp", delta_color="inverse")
    c.metric("Scenario flag", "High risk" if p2 >= THR else "Below threshold")

    prods_range = list(range(1, 5))
    curve = pd.DataFrame({"NumOfProducts": prods_range,
                          "Active": [score({**cust, "NumOfProducts": n, "IsActiveMember": 1}) for n in prods_range],
                          "Inactive": [score({**cust, "NumOfProducts": n, "IsActiveMember": 0}) for n in prods_range]})
    fig = px.line(curve.melt("NumOfProducts", var_name="Member", value_name="Churn probability"),
                  x="NumOfProducts", y="Churn probability", color="Member", markers=True,
                  title="Churn probability vs. number of products (other inputs as set above)")
    fig.add_hline(y=THR, line_dash="dash", annotation_text="threshold")
    st.plotly_chart(fig, width="stretch")

    ages = list(range(20, 81, 5))
    fig2 = px.line(x=ages, y=[score({**cust, "Age": a_}) for a_ in ages], markers=True,
                   labels={"x": "Age", "y": "Churn probability"}, title="Churn probability vs. age")
    st.plotly_chart(fig2, width="stretch")

# ------------------------------------------------------------------ Tab 3
with tab3:
    ts = load_csv("test_scores.csv")
    ts["Actual"] = ts["y_true"].map({0: "Retained", 1: "Churned"})
    fig = px.histogram(ts, x="proba", color="Actual", nbins=40, barmode="stack",
                       color_discrete_map={"Retained": "#4c72b0", "Churned": "#c44e52"},
                       labels={"proba": "Predicted churn probability"},
                       title="Held-out test set: predicted churn probability")
    fig.add_vline(x=THR, line_dash="dash", annotation_text=f"threshold {THR:.2f}")
    st.plotly_chart(fig, width="stretch")
    bands = pd.cut(ts["proba"], [0, 0.2, THR, 1.0], labels=["Low", "Medium", "High"], include_lowest=True)
    summ = ts.groupby(bands, observed=False).agg(Customers=("y_true", "size"),
                                                  ActualChurnRate=("y_true", "mean")).reset_index()
    summ.columns = ["Risk band", "Customers", "Actual churn rate"]
    summ["Actual churn rate"] = (summ["Actual churn rate"] * 100).round(1).astype(str) + "%"
    st.dataframe(summ, hide_index=True, width="stretch")

    st.subheader("Score a batch of customers")
    up = st.file_uploader("Upload CSV with the raw customer columns", type="csv")
    if up is not None:
        try:
            df_up = pd.read_csv(up)
            out = df_up.copy()
            out["ChurnProbability"] = model.predict_proba(engineer(df_up))[:, 1]
            out["ChurnFlag"] = (out["ChurnProbability"] >= THR).astype(int)
            st.dataframe(out.head(100), width="stretch")
            st.download_button("Download scored CSV", out.to_csv(index=False), "scored_customers.csv")
        except Exception as e:
            st.error(f"Could not score file: {e}")

# ------------------------------------------------------------------ Tab 4
with tab4:
    imp = load_csv("feature_importance.csv").sort_values("Importance")
    fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                 title="Permutation importance (drop in ROC-AUC)")
    st.plotly_chart(fig, width="stretch")
    figs = ROOT / "reports" / "figures"
    cols = st.columns(2)
    for col, (f, cap) in zip(cols, [("shap_summary.png", "SHAP summary"),
                                    ("partial_dependence.png", "Partial dependence")]):
        if (figs / f).exists():
            col.image(str(figs / f), caption=cap)

# ------------------------------------------------------------------ Tab 5
with tab5:
    st.dataframe(load_csv("model_comparison.csv"), hide_index=True, width="stretch")
    m = st.columns(5)
    for c_, k in zip(m, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        c_.metric(k.replace("_", " ").title(), f"{metrics[k]:.3f}")
    figs = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2)
    if (figs / "roc_curves.png").exists():
        c1.image(str(figs / "roc_curves.png"))
    if (figs / "confusion_matrix.png").exists():
        c2.image(str(figs / "confusion_matrix.png"))
    with st.expander("Exploratory data analysis"):
        df = load_data()
        col = st.selectbox("Churn rate by", ["Geography", "Gender", "NumOfProducts", "IsActiveMember", "HasCrCard"])
        r = (df.groupby(col)["Exited"].mean() * 100).reset_index()
        st.plotly_chart(px.bar(r, x=col, y="Exited", labels={"Exited": "Churn rate (%)"}), width="stretch")
