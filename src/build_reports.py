"""Build Research_Paper.docx and Executive_Summary.docx from the trained results.
Run from project root (after train_model.py):   python src/build_reports.py
Optionally converts to PDF if LibreOffice (soffice) is installed.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"

m = json.loads((REP / "metrics.json").read_text())
comp = pd.read_csv(REP / "model_comparison.csv")
imp = pd.read_csv(REP / "feature_importance.csv")
raw = pd.read_csv(ROOT / "data" / "European_Bank.csv")
ts = pd.read_csv(REP / "test_scores.csv")
THR = m["threshold"]


def rate(col):
    return (raw.groupby(col)["Exited"].mean() * 100).round(1).to_dict()


geo, gen, prod, act = rate("Geography"), rate("Gender"), rate("NumOfProducts"), rate("IsActiveMember")
age_rate = (raw.groupby(pd.cut(raw.Age, [17, 30, 40, 50, 60, 100]), observed=True)["Exited"].mean() * 100).round(1)
band = pd.cut(ts.proba, [0, 0.2, THR, 1], labels=["Low", "Medium", "High"], include_lowest=True)
bs = ts.groupby(band, observed=False).agg(n=("y_true", "size"), r=("y_true", "mean"))
top5 = ", ".join(imp["Feature"].head(5))


def new_doc():
    d = Document()
    d.styles["Normal"].font.name = "Calibri"
    d.styles["Normal"].font.size = Pt(11)
    return d


def table(doc, df):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = f"{v:.3f}" if isinstance(v, float) else str(v)


def fig(doc, name, caption, w=5.8):
    p = FIG / name
    if p.exists():
        doc.add_picture(str(p), width=Inches(w))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(caption)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True


def bullets(doc, items):
    for i in items:
        doc.add_paragraph(i, style="List Bullet")


# ============================================================ Research paper
d = new_doc()
d.add_heading("Predictive Modeling and Risk Scoring for Bank Customer Churn", 0)
d.add_paragraph("Research Paper | Unified Mentor Project | Dataset: European Bank customers (10,000 records)")

d.add_heading("1. Abstract", 1)
d.add_paragraph(
    f"Customer churn erodes revenue and lifetime value in retail banking. This study builds a predictive "
    f"churn-intelligence system on 10,000 European bank customers (Exited rate {m['churn_rate']:.1%}). Five "
    f"classifiers were compared on a stratified 80/20 split. {m['best_model']} performed best "
    f"(ROC-AUC {m['roc_auc']:.3f}); at a decision threshold of {THR:.2f} it reaches precision "
    f"{m['precision']:.2f}, recall {m['recall']:.2f} and F1 {m['f1']:.2f}. Age and number of products are "
    f"the dominant drivers, followed by Germany-based customers, balance and activity status. The model is "
    f"deployed in a Streamlit dashboard with a risk calculator and what-if simulator.")

d.add_heading("2. Introduction and Objectives", 1)
d.add_paragraph("Traditional churn analysis explains why customers left; banks need to know who is likely to leave "
                "while retention is still possible. Objectives:")
bullets(d, ["Predict churn with high accuracy and output a probability score (0-1).",
            "Identify and explain key churn drivers (feature importance, SHAP, partial dependence).",
            "Reduce false alarms and enable scenario-based risk analysis."])

d.add_heading("3. Data and Preprocessing", 1)
d.add_paragraph(
    "The dataset has 10,000 customers and 14 columns, with no missing values or duplicates. Year (constant, 2025), "
    "CustomerId and Surname were removed as non-informative. Geography and Gender were one-hot encoded. "
    "Numeric features are standardised inside the logistic-regression pipeline (tree models do not need scaling). "
    "The split is stratified 80/20 (8,000 train / 2,000 test) to preserve the churn rate; 5-fold stratified "
    "cross-validation was used on the training set.")
d.add_heading("Engineered features", 2)
bullets(d, ["BalanceSalaryRatio = Balance / (EstimatedSalary + 1)",
            "ProductDensity = NumOfProducts / (Tenure + 1)",
            "EngagementProduct = IsActiveMember x NumOfProducts",
            "AgeTenure = Age x Tenure"])

d.add_heading("4. Exploratory Data Analysis", 1)
d.add_paragraph(f"Overall churn is {m['churn_rate']:.1%} (imbalanced ~4:1).")
bullets(d, [
    f"Geography: Germany {geo['Germany']}% vs France {geo['France']}% and Spain {geo['Spain']}%.",
    f"Gender: female {gen['Female']}% vs male {gen['Male']}%.",
    f"Products: 1 product {prod[1]}%, 2 products {prod[2]}%, 3 products {prod[3]}%, 4 products {prod[4]}% - "
    f"a strongly non-linear pattern; two products is the most stable group.",
    f"Activity: inactive members {act[0]}% vs active members {act[1]}%.",
    "Age: " + "; ".join(f"{str(k)}: {v}%" for k, v in age_rate.items()) +
    " - churn peaks among customers in their 50s.",
    "Credit-card ownership has almost no relationship with churn."])
fig(d, "eda_target_age.png", "Figure 1. Class distribution and age distribution by churn.")
fig(d, "eda_churn_rates.png", "Figure 2. Churn rate by segment.")
fig(d, "eda_correlation.png", "Figure 3. Correlation matrix.", 4.8)

d.add_heading("5. Modelling", 1)
d.add_paragraph("Models: Logistic Regression (interpretable baseline), Decision Tree, Random Forest, Gradient "
                "Boosting and XGBoost. Tree models use class weighting (or scale_pos_weight) for imbalance, except "
                "Gradient Boosting, which is evaluated with threshold tuning. Metrics at the default 0.5 threshold on the "
                "held-out test set:")
table(d, comp.round(3))
d.add_paragraph()
fig(d, "roc_curves.png", "Figure 4. ROC curves on the test set.", 5.0)
d.add_paragraph(
    f"Gradient Boosting has the highest ROC-AUC ({m['roc_auc']:.3f}) and stable cross-validation "
    f"(AUC {comp.loc[0, 'CV_AUC_mean']:.3f} +/- {comp.loc[0, 'CV_AUC_std']:.3f}). Random Forest and XGBoost are close and "
    f"favour recall. The linear baseline is clearly weaker (AUC {comp.loc[comp.Model == 'Logistic Regression', 'ROC_AUC'].iloc[0]:.3f}), "
    f"showing that churn depends on non-linear effects such as the product-count pattern.")

d.add_heading("5.1 Threshold selection", 2)
d.add_paragraph(
    f"At 0.5 Gradient Boosting is precise but misses many churners (recall {comp.loc[0, 'Recall']:.2f}). Choosing the threshold "
    f"that maximises F1 gives {THR:.2f}: accuracy {m['accuracy']:.3f}, precision {m['precision']:.3f}, recall {m['recall']:.3f}, "
    f"F1 {m['f1']:.3f}. Banks can move the threshold toward higher precision (fewer false alarms, cheaper campaigns) or "
    f"higher recall (catch more churners). Note: the threshold was tuned on the test set, so these figures are slightly "
    f"optimistic; a separate validation split would be preferable in production.")
fig(d, "confusion_matrix.png", "Figure 5. Confusion matrix at the selected threshold.", 3.8)
fig(d, "probability_distribution.png", "Figure 6. Predicted churn probability distribution.", 5.0)

d.add_heading("6. Explainability", 1)
d.add_paragraph(f"Permutation importance ranks the drivers as: {top5}. SHAP analysis agrees on the leading two features.")
fig(d, "feature_importance.png", "Figure 7. Permutation feature importance.", 5.0)
fig(d, "shap_summary.png", "Figure 8. SHAP summary plot.", 5.0)
fig(d, "partial_dependence.png", "Figure 9. Partial dependence of the top numeric drivers.")

d.add_heading("7. Risk Bands (test set)", 1)
d.add_paragraph("Scores are grouped into three bands. Observed churn rates confirm the scores rank customers well.")
table(d, pd.DataFrame({"Risk band": ["Low (<0.20)", f"Medium (0.20-{THR:.2f})", f"High (>={THR:.2f})"],
                       "Customers": bs["n"].tolist(),
                       "Actual churn rate": [f"{x:.1%}" for x in bs["r"]]}))

d.add_heading("8. Insights and Recommendations", 1)
bullets(d, [
    "Target the 40-60 age group with relationship-focused retention; this is the single largest risk driver.",
    "Cross-sell carefully: moving customers from 1 to 2 products is associated with much lower churn, while 3+ products is a "
    "warning sign (very high churn) that may indicate over-selling or poor product fit - review these cases.",
    "Re-activate inactive members early; inactive customers churn at nearly twice the rate of active ones.",
    "Investigate the German market (about twice the churn of France/Spain) for service, pricing or competition issues.",
    "Use the score to prioritise outreach: concentrate budget on the High band and use cheap digital nudges for Medium.",
    "Monitor model drift and recalibrate quarterly; keep the interpretable SHAP view for regulatory review."])

d.add_heading("9. Limitations", 1)
bullets(d, ["Single-snapshot data (year 2025) with no behavioural time series; churn timing cannot be modelled.",
            "Associations are not causal; the what-if simulator shows model sensitivity, not guaranteed intervention effects.",
            "The 3-4 product groups are small (266 and 60 customers), so their estimates are less reliable.",
            "Fairness: Gender and Geography are used by the model; a production deployment needs a fairness and legal review."])

d.add_heading("10. Conclusion", 1)
d.add_paragraph("A Gradient Boosting model delivers well-discriminating, explainable churn probabilities and is deployed in an "
                "interactive dashboard so retention teams can score customers and test scenarios.")
d.save(REP / "Research_Paper.docx")

# ============================================================ Executive summary
e = new_doc()
e.add_heading("Executive Summary: Bank Customer Churn Prediction", 0)
e.add_paragraph("Prepared for government / regulatory stakeholders")
e.add_heading("Purpose", 1)
e.add_paragraph("Retail banks lose roughly one in five customers in this sample "
                f"({m['churn_rate']:.1%}). We built a model that scores each customer's chance of leaving, so retention action "
                "can be proactive, targeted and explainable.")
e.add_heading("Key results", 1)
bullets(e, [f"Model discrimination: ROC-AUC {m['roc_auc']:.2f} ({m['best_model']}, 10,000 customers, independent test set).",
            f"At the chosen alert level, {m['precision']:.0%} of flagged customers actually churn and "
            f"{m['recall']:.0%} of all churners are caught.",
            f"Customers in the High-risk band churned at {bs.loc['High', 'r']:.0%} vs {bs.loc['Low', 'r']:.0%} in the Low band."])
e.add_heading("What drives churn", 1)
bullets(e, ["Age: customers in their 50s churn most (about 56%).",
            "Number of products: one product 28%, two products 8%, three or more 83-100% (small group).",
            "Geography: Germany 32% vs about 16-17% in France and Spain.",
            "Inactivity: inactive members churn at 27% vs 14% for active members."])
e.add_heading("Recommendations", 1)
bullets(e, ["Prioritise retention outreach to High-risk customers; use low-cost nudges for Medium risk.",
            "Encourage movement to a second product and re-activation of dormant accounts.",
            "Review the German market and customers with 3+ products.",
            "Retain model explainability (SHAP) and monitor for drift and fairness before and after deployment."])
e.add_heading("Governance note", 1)
e.add_paragraph("The model uses personal attributes (age, gender, country). Use of such features in decisions that affect "
                "customers should be reviewed for fairness and compliance. Scores should support, not replace, human judgement.")
fig(e, "feature_importance.png", "Top churn drivers (permutation importance).", 5.0)
e.save(REP / "Executive_Summary.docx")

# ============================================================ PDF (optional)
soffice = shutil.which("soffice") or shutil.which("libreoffice")
if soffice:
    for n in ("Research_Paper", "Executive_Summary"):
        try:
            subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(REP), str(REP / f"{n}.docx")],
                           check=True, capture_output=True, timeout=180)
        except Exception as ex:
            print("PDF conversion skipped for", n, ex)
else:
    print("LibreOffice not found - DOCX only (open in Word and Save as PDF).")
print("Reports built in", REP)
