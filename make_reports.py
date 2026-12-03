"""Build the written deliverables (Word documents) from the trained-model outputs.

Usage:
    python make_reports.py
    python make_reports.py --author "Your Name"

Creates reports/Research_Paper.docx and reports/Executive_Summary.docx.
All numbers are read from outputs/metrics.json, so re-training and re-running
this script keeps the documents consistent with the model.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src import config
from src.features import PRETTY

NAVY = RGBColor(0x18, 0x4F, 0x95)
INK = RGBColor(0x0B, 0x0B, 0x0B)
GREY = RGBColor(0x52, 0x51, 0x4E)
FIG = config.FIG_DIR


# ----------------------------------------------------------------------------
# docx helpers
# ----------------------------------------------------------------------------
def new_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(1)
    sec.top_margin = sec.bottom_margin = Inches(0.9)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.12
    for name, size, before, after in [("Heading 1", 17, 18, 6), ("Heading 2", 13, 12, 4), ("Heading 3", 11.5, 8, 3)]:
        h = doc.styles[name]
        h.font.name = "Calibri"
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = NAVY
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True
    return doc


def add_page_number_footer(doc: Document, label: str) -> None:
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{label}  |  Page ")
    r.font.size = Pt(9)
    r.font.color.rgb = GREY
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        run = p.add_run()
        run.font.size = Pt(9)
        run.font.color.rgb = GREY
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def para(doc, text="", bold=False, italic=False, size=None, color=None, align=None, after=None, style=None):
    p = doc.add_paragraph(style=style)
    if text:
        add_rich(p, text, bold=bold, italic=italic, size=size, color=color)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def add_rich(p, text, bold=False, italic=False, size=None, color=None):
    """Supports **bold** segments inside text."""
    text = text.replace("`", "")
    parts = text.split("**")
    for i, seg in enumerate(parts):
        if not seg:
            continue
        r = p.add_run(seg)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def bullets(doc, items, style="List Bullet"):
    for t in items:
        p = doc.add_paragraph(style=style)
        add_rich(p, t)
        p.paragraph_format.space_after = Pt(3)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(doc, header, rows, widths=None, font=9.5, align_right_from=1):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font)
        r.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, "184F95")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(font)
            if i >= align_right_from:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if ri % 2 == 1:
                shade(cells[i], "F3F6FA")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.space_before = Pt(1)
    # keep each table on one page (all rows except the last stay with the next row)
    for row in t.rows[:-1]:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, name, caption, width=6.2):
    path = FIG / name
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = GREY


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


# ----------------------------------------------------------------------------
# Data pulled from metrics
# ----------------------------------------------------------------------------
def load_everything():
    if not config.METRICS_PATH.exists():
        sys.exit("outputs/metrics.json not found. Run `python train_model.py` first.")
    m = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    seg = {k: pd.DataFrame(v) for k, v in m["dataset"]["segments"].items()}
    comp = pd.read_csv(config.COMPARISON_PATH)
    return m, seg, comp


def rate(seg, key, col, val):
    d = seg[key]
    return float(d.loc[d[col].astype(str) == str(val), "churn_rate"].iloc[0])


def count(seg, key, col, val):
    d = seg[key]
    return int(d.loc[d[col].astype(str) == str(val), "customers"].iloc[0])


# ----------------------------------------------------------------------------
# Research paper
# ----------------------------------------------------------------------------
def build_paper(author: str) -> Path:
    m, seg, comp = load_everything()
    ds, tm, t50 = m["dataset"], m["test_metrics"], m["test_metrics_at_0.50"]
    best, thr = m["best_model"], m["threshold"]
    dec = pd.DataFrame(m["deciles"])
    thr_tbl = pd.DataFrame(m["threshold_table"])
    abl = pd.DataFrame(m["ablation"])
    fair = pd.DataFrame(m["fairness"])
    top2 = float(dec.loc[dec["decile"] <= 2, "churners"].sum() / dec["churners"].sum())
    top1_rate, top1_lift = float(dec.iloc[0]["churn_rate"]), float(dec.iloc[0]["lift"])
    shap_top = [r["feature"] for r in m["top_shap"][:4]]
    perm = pd.DataFrame(m["top_permutation"])

    doc = new_document()
    add_page_number_footer(doc, "Predictive Modeling and Risk Scoring for Bank Customer Churn")

    # ---- Title block ----
    para(doc, "", after=60)
    para(doc, "RESEARCH PAPER", bold=True, size=11, color=GREY, after=4)
    para(doc, "Predictive Modeling and Risk Scoring for Bank Customer Churn", bold=True, size=26, color=NAVY, after=8)
    para(doc, "Early identification of customers likely to leave, explainable churn drivers and "
              "scenario-based retention analysis", size=13, color=GREY, after=24)
    meta = [("Dataset", "European_Bank.csv: 10,000 retail customers in France, Germany and Spain"),
            ("Models", "Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost"),
            ("Selected model", f"{best} (test ROC-AUC {tm['roc_auc']:.3f})"),
            ("Date", date.today().strftime("%d %B %Y"))]
    if author:
        meta.insert(0, ("Author", author))
    table(doc, ["Item", "Detail"], meta, widths=[1.5, 5.0], align_right_from=9)
    doc.add_page_break()

    # ---- Abstract ----
    doc.add_heading("Abstract", 1)
    para(doc, (
        f"Customer churn erodes lifetime value, revenue stability and cross-sell potential in retail banking. Traditional "
        f"analysis explains why customers left; this study builds a system that scores customers **before** they leave. "
        f"Using {ds['n_customers']:,} customer records ({pct(ds['churn_rate'])} churned), we engineered behavioural features, "
        f"tuned five classifiers with stratified {m['cv_folds']}-fold cross-validation and evaluated them on a held-out stratified "
        f"test set. {best} was selected on cross-validated ROC-AUC and reaches a test ROC-AUC of **{tm['roc_auc']:.3f}**, with "
        f"precision **{tm['precision']:.2f}**, recall **{tm['recall']:.2f}** and F1 **{tm['f1']:.2f}** at a tuned decision threshold "
        f"of {thr:.2f}. Contacting only the {20}% highest-risk customers reaches {pct(top2, 0)} of all churners. SHAP values, "
        f"permutation importance and partial dependence show that age and the number of products held are by far the strongest "
        f"drivers, followed by geography, activity status and balance-related ratios. A Streamlit dashboard provides a risk "
        f"calculator, probability distributions, a feature-importance dashboard and a what-if simulator."))

    # ---- 1 Introduction ----
    doc.add_heading("1. Introduction and Business Context", 1)
    para(doc, "Customer churn directly affects customer lifetime value (CLV), revenue stability, cross-sell and up-sell potential and "
              "the long-term competitiveness of retail banks. Acquiring a new customer is typically more expensive than keeping an "
              "existing one, so the ability to identify at-risk customers early is commercially valuable.")
    para(doc, "Despite rich customer-level data, many banks still lack accurate churn prediction models, quantitative risk scores "
              "and explainable insight into churn drivers. Retention activity is therefore reactive, broad and costly. This project "
              "addresses that gap with the following objectives:")
    bullets(doc, [
        "**Primary:** predict churn with high accuracy, generate churn probability scores and identify the key churn drivers.",
        "**Secondary:** reduce false positives, improve model interpretability and enable scenario-based risk analysis.",
    ])

    # ---- 2 Data ----
    doc.add_heading("2. Data Description and Quality", 1)
    para(doc, f"The dataset contains {ds['n_customers']:,} customers and 14 columns. The target `Exited` equals 1 if the customer churned "
              f"and 0 if retained. {ds['n_churned']:,} customers ({pct(ds['churn_rate'])}) churned, so the classes are moderately imbalanced.")
    table(doc, ["Column", "Description", "Use in modelling"], [
        ("CustomerId, Surname", "Identifier and surname", "Dropped (non-informative)"),
        ("Year", "Snapshot year (2025 for all rows)", "Dropped (constant)"),
        ("CreditScore", "Creditworthiness", "Numeric feature"),
        ("Geography", "France, Spain, Germany", "One-hot encoded"),
        ("Gender", "Male / Female", "One-hot encoded"),
        ("Age", "Customer age", "Numeric feature"),
        ("Tenure", "Years with the bank (0-10)", "Numeric feature"),
        ("Balance", "Account balance", "Numeric feature"),
        ("NumOfProducts", "Number of bank products (1-4)", "Numeric feature"),
        ("HasCrCard", "Credit card ownership", "Binary feature"),
        ("IsActiveMember", "Activity indicator", "Binary feature"),
        ("EstimatedSalary", "Estimated annual salary", "Numeric feature"),
        ("Exited", "Churn indicator", "Target"),
    ], widths=[1.6, 2.7, 2.2], align_right_from=9)
    para(doc, f"**Data quality.** No missing values or duplicate rows were found, so imputation was not needed (the pipeline still "
              f"imputes the median / mode defensively). {pct(ds['zero_balance_share'], 0)} of customers hold a zero balance, which is "
              f"a genuine state (e.g. current accounts) rather than an error and was retained.")

    # ---- 3 EDA ----
    doc.add_heading("3. Exploratory Data Analysis", 1)
    figure(doc, "eda_class_balance.png", "Figure 1. Class balance of the target variable.", width=3.8)
    doc.add_heading("3.1 Churn by customer segment", 2)
    figure(doc, "eda_churn_by_segment.png", "Figure 2. Churn rate by segment. The dashed line is the portfolio average.", width=6.5)
    ge, gf, gs = (rate(seg, "Geography", "Geography", g) for g in ("Germany", "France", "Spain"))
    p1, p2, p3, p4 = (rate(seg, "NumOfProducts", "NumOfProducts", k) for k in (1, 2, 3, 4))
    n3, n4 = (count(seg, "NumOfProducts", "NumOfProducts", k) for k in (3, 4))
    a0, a1 = rate(seg, "IsActiveMember", "IsActiveMember", 0), rate(seg, "IsActiveMember", "IsActiveMember", 1)
    fF, fM = rate(seg, "Gender", "Gender", "Female"), rate(seg, "Gender", "Gender", "Male")
    ab = {k: rate(seg, "AgeBand", "AgeBand", k) for k in ("<30", "30-39", "40-49", "50-59", "60+")}
    bullets(doc, [
        f"**Geography.** Germany churns at {pct(ge)}, about twice the rate of France ({pct(gf)}) and Spain ({pct(gs)}).",
        f"**Number of products is non-linear.** Customers with two products are the most loyal ({pct(p2)}); single-product customers "
        f"churn at {pct(p1)}. The small groups holding three ({n3} customers) or four ({n4}) products churn at {pct(p3, 0)} and {pct(p4, 0)}.",
        f"**Engagement matters.** Inactive members churn at {pct(a0)} versus {pct(a1)} for active members.",
        f"**Age.** Churn rises sharply from {pct(ab['30-39'])} (30-39) to {pct(ab['40-49'])} (40-49) and peaks at {pct(ab['50-59'], 0)} for 50-59 "
        f"year-olds. Churners average {ds['mean_age_churned']:.1f} years versus {ds['mean_age_retained']:.1f} for retained customers.",
        f"**Gender.** Female customers churn more ({pct(fF)}) than male customers ({pct(fM)}).",
        f"**Credit card ownership** makes almost no difference ({pct(rate(seg, 'HasCrCard', 'HasCrCard', 1))} vs "
        f"{pct(rate(seg, 'HasCrCard', 'HasCrCard', 0))}).",
    ])
    doc.add_heading("3.2 Distributions and correlations", 2)
    figure(doc, "eda_age_distribution.png", "Figure 3. Age distribution of retained versus churned customers.", width=5.2)
    figure(doc, "eda_balance_creditscore.png", "Figure 4. Balance (non-zero) and credit-score distributions by churn status.", width=6.3)
    corr = ds["corr_with_target"]
    para(doc, f"Linear correlations with churn are modest: age {corr['Age']:+.2f}, balance {corr['Balance']:+.2f}, activity "
              f"{corr['IsActiveMember']:+.2f}, and near zero for credit score, tenure, salary and card ownership. The product-count "
              f"effect is U-shaped, so its linear correlation ({corr['NumOfProducts']:+.2f}) badly understates its importance. This is one "
              f"reason non-linear tree-based models outperform logistic regression here.")
    figure(doc, "eda_correlation.png", "Figure 5. Correlation matrix.", width=4.6)

    # ---- 4 Method ----
    doc.add_heading("4. Methodology", 1)
    doc.add_heading("4.1 Pre-processing", 2)
    bullets(doc, [
        "Removed non-informative columns (`CustomerId`, `Surname`) and the constant `Year` column.",
        "Handled missing values defensively (median for numeric, mode for categorical); none were present.",
        "One-hot encoded `Geography` (reference: France) and `Gender` (reference: Female).",
        "Scaled features only where required (standardisation inside the Logistic Regression pipeline; tree models are scale-invariant).",
    ])
    doc.add_heading("4.2 Feature engineering", 2)
    table(doc, ["Derived feature", "Definition", "Rationale"], [
        ("Balance-to-salary ratio", "Balance / (Salary + 1)", "Share of income held at the bank: depth of financial relationship"),
        ("Product density", "NumOfProducts / (Tenure + 1)", "Speed at which the customer adopted products"),
        ("Engagement x products", "IsActiveMember x NumOfProducts", "Active use of a multi-product relationship"),
        ("Age x tenure", "Age x Tenure", "Interaction of life stage and loyalty"),
        ("Tenure / age ratio", "Tenure / Age", "Share of adult life spent with the bank"),
    ], widths=[1.8, 2.3, 2.4], align_right_from=9)
    doc.add_heading("4.3 Train-test strategy", 2)
    sp = m["split"]
    para(doc, f"The data were split 80/20 with stratification on the target, preserving the churn rate ({pct(sp['train_churn_rate'])} in "
              f"the {sp['train']:,} training rows and {pct(sp['test_churn_rate'])} in the {sp['test']:,} test rows). All tuning used "
              f"stratified {m['cv_folds']}-fold cross-validation on the training set only; **the test set was never used to tune "
              f"hyper-parameters, choose the model or choose the threshold.**")
    doc.add_heading("4.4 Models and tuning", 2)
    para(doc, "Logistic Regression is the interpretable baseline. Decision Tree, Random Forest, Gradient Boosting and XGBoost cover "
              "the tree-based and advanced families. Hyper-parameters were tuned by grid search (Logistic Regression, Decision Tree) or "
              "randomised search (ensembles) maximising cross-validated ROC-AUC.")
    para(doc, "Models were trained **without class re-weighting** so that predicted values remain close to true probabilities, which "
              "is what a risk score requires. Class imbalance is handled instead by choosing the decision threshold: the value that "
              "maximises F1 on out-of-fold training predictions.")
    doc.add_heading("4.5 Evaluation metrics", 2)
    table(doc, ["Metric", "Purpose"], [
        ("Accuracy", "Overall correctness"), ("Precision", "Controls false churn alarms"),
        ("Recall", "Captures actual churners"), ("F1-score", "Balances precision and recall"),
        ("ROC-AUC", "Threshold-independent discrimination"),
    ], widths=[1.6, 4.9], align_right_from=9)

    # ---- 5 Results ----
    doc.add_heading("5. Results", 1)
    doc.add_heading("5.1 Model comparison", 2)
    rows = [(r.model, f"{r.cv_auc_mean:.3f} +/- {r.cv_auc_std:.3f}", f"{r.threshold:.2f}", f"{r.accuracy:.3f}",
             f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.roc_auc:.3f}") for r in comp.itertuples()]
    table(doc, ["Model", "CV ROC-AUC", "Thr.", "Accuracy", "Precision", "Recall", "F1", "Test ROC-AUC"], rows,
          widths=[1.55, 1.1, 0.5, 0.75, 0.75, 0.65, 0.55, 0.85], font=9)
    para(doc, f"All metrics except CV ROC-AUC are measured on the held-out test set at each model's own F1-optimal threshold. "
              f"{best} achieves the highest cross-validated and test ROC-AUC. XGBoost and Random Forest are close behind, confirming "
              f"that the signal is robust across ensemble methods. The Logistic Regression baseline (ROC-AUC "
              f"{comp.loc[comp.model == 'Logistic Regression', 'roc_auc'].iloc[0]:.3f}) is clearly weaker because it cannot represent the "
              f"U-shaped product effect and the age peak without manual feature work.")
    figure(doc, "model_comparison.png", "Figure 6. Test-set metrics for all models.", width=6.4)
    figure(doc, "roc_curves.png", "Figure 7. ROC curves for all models.", width=4.4)

    doc.add_heading(f"5.2 Selected model: {best}", 2)
    table(doc, ["Metric", f"At threshold {thr:.2f} (tuned)", "At threshold 0.50"], [
        ("Accuracy", f"{tm['accuracy']:.3f}", f"{t50['accuracy']:.3f}"),
        ("Precision", f"{tm['precision']:.3f}", f"{t50['precision']:.3f}"),
        ("Recall", f"{tm['recall']:.3f}", f"{t50['recall']:.3f}"),
        ("F1-score", f"{tm['f1']:.3f}", f"{t50['f1']:.3f}"),
        ("ROC-AUC", f"{tm['roc_auc']:.3f}", f"{t50['roc_auc']:.3f}"),
        ("Confusion (TN / FP / FN / TP)", f"{tm['tn']} / {tm['fp']} / {tm['fn']} / {tm['tp']}",
         f"{t50['tn']} / {t50['fp']} / {t50['fn']} / {t50['tp']}"),
    ], widths=[2.4, 2.1, 2.0])
    para(doc, f"The default 0.50 threshold gives high precision ({t50['precision']:.2f}) but finds fewer than half of the churners "
              f"(recall {t50['recall']:.2f}). Lowering the threshold to {thr:.2f} trades some precision for much better recall "
              f"({tm['recall']:.2f}) and the best F1. Because the right balance depends on the cost of a retention offer versus the value "
              f"of a saved customer, the dashboard exposes the threshold as an adjustable control.")
    figure(doc, "confusion_matrix.png", "Figure 8. Confusion matrix on the test set at the tuned threshold.", width=3.7)
    figure(doc, "threshold_tradeoff.png", "Figure 9. Precision, recall and F1 as the threshold changes.", width=5.4)

    pick = thr_tbl[thr_tbl["threshold"].isin([0.20, 0.30, 0.40, 0.50, 0.60])]
    table(doc, ["Threshold", "Precision", "Recall", "F1", "Customers flagged"],
          [(f"{r.threshold:.2f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", pct(r.flagged_share)) for r in pick.itertuples()],
          widths=[1.2, 1.2, 1.2, 1.2, 1.7])
    para(doc, "Reducing false positives (a secondary objective) therefore means moving to a higher threshold and accepting lower recall; "
              "the table above shows the exact price of each choice.")

    doc.add_heading("5.3 Probability quality and targeting value", 2)
    figure(doc, "calibration_curve.png", "Figure 10. Calibration: predicted probabilities against observed churn rates.", width=3.9)
    para(doc, "Predicted probabilities track observed churn rates closely, so the output can be read as a genuine risk score rather than "
              "only a ranking.")
    figure(doc, "cumulative_gains.png", "Figure 11. Cumulative gains: share of churners reached when contacting the riskiest customers first.", width=4.6)
    para(doc, f"The top risk decile has an actual churn rate of {pct(top1_rate, 0)} ({top1_lift:.1f}x the portfolio average). Contacting "
              f"just the top 20% of customers reaches **{pct(top2, 0)}** of all churners, against 20% under random targeting.")

    # ---- 6 Explainability ----
    doc.add_heading("6. Model Explainability", 1)
    para(doc, "Explainability is critical for regulatory compliance and business trust. Three complementary views were produced.")
    doc.add_heading("6.1 Feature importance", 2)
    figure(doc, "feature_importance.png", "Figure 12. Built-in and permutation feature importance.", width=6.5)
    pm = perm.set_index("feature")["auc_drop_mean"]
    para(doc, f"Permutation importance (the loss in test ROC-AUC when a feature is shuffled) is dominated by **Age** "
              f"({pm.get('Age', 0):.3f}) and **Number of products** ({pm.get('NumOfProducts', 0):.3f}); every other feature contributes "
              f"less than {pm.drop(['Age', 'NumOfProducts']).max():.3f}. Geography (Germany), balance, the engagement-product interaction, "
              f"the balance-to-salary ratio and activity status form the second tier.")
    doc.add_heading("6.2 SHAP analysis", 2)
    figure(doc, "shap_summary.png", "Figure 13. SHAP summary plot (each dot is a customer; colour is the feature value).", width=5.6)
    para(doc, "SHAP attributes each prediction to the features that pushed it up or down. Key reading of the summary plot: "
              "(i) risk rises steeply with age through the 40s and 50s; (ii) holding exactly two products lowers risk while one, three "
              "or four raise it; (iii) being in Germany raises risk; (iv) being a male customer and being an active member lower it. "
              "The dashboard shows the same decomposition for any individual customer.")
    doc.add_heading("6.3 Partial dependence", 2)
    figure(doc, "partial_dependence.png", "Figure 14. Partial dependence on raw inputs.", width=6.5)
    para(doc, "Partial dependence was computed on the raw customer inputs, so derived features are recomputed as an input changes. It "
              "confirms the age peak around the mid-50s, the sharp jump in risk at three or more products, the lower risk of active "
              "members and the mild effects of balance, tenure and credit score.")
    doc.add_heading("6.4 Do we need demographics?", 2)
    figure(doc, "demographic_ablation.png", "Figure 15. Test ROC-AUC when demographic features are removed (same hyper-parameters).", width=5.4)
    a_all, a_nog, a_nogg, a_beh = abl["roc_auc"].tolist()
    para(doc, f"Removing gender costs little ({a_all:.3f} to {a_nog:.3f}); removing gender and geography gives {a_nogg:.3f}. Removing age as well "
              f"drops ROC-AUC to {a_beh:.3f}. Age is therefore the single most informative attribute, but it is not actionable. Product "
              f"holding and activity status are the actionable levers that retention teams can influence, and they carry "
              f"most of the remaining signal.")
    doc.add_heading("6.5 Group-level behaviour", 2)
    table(doc, ["Attribute", "Group", "Customers", "Actual churn", "Avg. predicted", "Flagged", "Recall", "Precision"],
          [(r.attribute, r.group, r.customers, pct(r.actual_churn_rate), pct(r.avg_predicted_probability), pct(r.flag_rate),
            pct(r.recall, 0), pct(r.precision, 0)) for r in fair.itertuples()],
          widths=[0.9, 0.85, 0.85, 0.9, 0.95, 0.7, 0.65, 0.8], font=9)
    para(doc, "Average predicted probabilities sit close to actual churn rates in every group, and differences in the share of customers "
              "flagged mirror real differences in churn (for example Germany). This is a basic consistency check, not a full fairness audit.")

    # ---- 7 Recommendations ----
    doc.add_heading("7. Insights and Recommendations", 1)
    recs = [
        ("1. Run proactive, tiered outreach from the risk score.",
         f"Score the base monthly and contact the highest-risk tier first. The top 20% by risk holds {pct(top2, 0)} of churners, so "
         f"outreach budget is used where it matters. Choose the threshold from the budget: at {thr:.2f} roughly "
         f"{pct(float((thr_tbl.loc[(thr_tbl['threshold'] - 0.3).abs().idxmin(), 'flagged_share'])), 0)} of customers are flagged."),
        ("2. Build a second-product programme for single-product customers.",
         f"Customers with two products churn at {pct(p2)} versus {pct(p1)} for one product. Pilot targeted second-product offers "
         f"with a control group to test whether the association is causal."),
        ("3. Investigate customers with three or more products before cross-selling further.",
         f"The 3-4 product groups ({n3 + n4} customers) churn at {pct(p3, 0)}-{pct(p4, 0)}. This points to a product, pricing or service problem "
         f"that needs root-cause review, not more cross-selling."),
        ("4. Re-engage inactive members.",
         f"Inactive members churn at {pct(a0)} versus {pct(a1)}. Usage triggers, salary-account switching incentives and "
         f"app-onboarding journeys are low-cost levers; the what-if simulator estimates their portfolio effect."),
        ("5. Add personal outreach for the 40-59 age group and for Germany.",
         f"Churn is {pct(ab['40-49'], 0)}-{pct(ab['50-59'], 0)} in these ages and {pct(ge, 0)} in Germany. Relationship-manager calls and a "
         f"review of German pricing and competitor offers are proportionate responses."),
        ("6. Govern the model.",
         "Monitor drift and calibration quarterly, retrain at least annually, keep a human in the loop for every customer-facing "
         "action, and document the use of age, gender and geography."),
    ]
    for head, body in recs:
        p = doc.add_paragraph()
        add_rich(p, f"**{head}** {body}")
        p.paragraph_format.space_after = Pt(5)

    # ---- 8 Limitations ----
    doc.add_heading("8. Limitations and Responsible Use", 1)
    bullets(doc, [
        "**Single snapshot.** All records come from 2025, so there is no time dimension; churn timing, seasonality and drift cannot be assessed.",
        "**Association, not causation.** What-if results show how predicted risk responds to inputs; they do not prove that changing an input "
        "changes real behaviour. Validate interventions with controlled pilots.",
        "**Small high-product groups.** Only a few hundred customers hold three or four products, so estimates for them are less stable.",
        "**No cost data.** Retention-offer cost and customer value are not in the dataset, so the optimal threshold is a business decision.",
        "**Sensitive attributes.** Age, gender and geography influence the score. Their use for retention marketing should be reviewed against "
        "data-protection and non-discrimination requirements, and they should not feed credit or eligibility decisions.",
    ])

    # ---- 9 Conclusion ----
    doc.add_heading("9. Conclusion", 1)
    para(doc, f"A tuned {best} model ranks churners well (test ROC-AUC {tm['roc_auc']:.3f}), outputs calibrated probabilities and, at a tuned "
              f"threshold, identifies about {pct(tm['recall'], 0)} of churners with {pct(tm['precision'], 0)} precision. Churn in this bank is driven mainly "
              f"by life stage (age) and by the shape of the product relationship (number of products and activity), with Germany as a "
              f"geographic hot-spot. Framing churn through engagement and product utilisation, rather than demographics alone, "
              f"gives retention teams levers they can actually pull. The accompanying Streamlit application turns the analysis into "
              f"an operational tool for risk scoring, driver analysis and scenario planning.")

    # ---- Appendix ----
    doc.add_heading("Appendix A. Selected hyper-parameters", 1)
    table(doc, ["Model", "Best hyper-parameters (cross-validated)"],
          [(n, ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in r["best_params"].items())) for n, r in m["models"].items()],
          widths=[1.6, 4.9], align_right_from=9, font=9)
    doc.add_heading("Appendix B. Reproducibility", 1)
    para(doc, f"Random seed {config.RANDOM_STATE}; Python libraries: scikit-learn {m['versions']['sklearn']}, pandas {m['versions']['pandas']}, "
              f"numpy {m['versions']['numpy']}. Run `python train_model.py`, then `python make_reports.py`, then `streamlit run app.py`.")

    out = config.REPORT_DIR / "Research_Paper.docx"
    doc.save(out)
    return out


# ----------------------------------------------------------------------------
# Executive summary
# ----------------------------------------------------------------------------
def build_summary(author: str) -> Path:
    m, seg, comp = load_everything()
    ds, tm = m["dataset"], m["test_metrics"]
    thr, best = m["threshold"], m["best_model"]
    dec = pd.DataFrame(m["deciles"])
    top2 = float(dec.loc[dec["decile"] <= 2, "churners"].sum() / dec["churners"].sum())
    ge = rate(seg, "Geography", "Geography", "Germany")
    p1, p2 = (rate(seg, "NumOfProducts", "NumOfProducts", k) for k in (1, 2))
    a0, a1 = rate(seg, "IsActiveMember", "IsActiveMember", 0), rate(seg, "IsActiveMember", "IsActiveMember", 1)
    ab50 = rate(seg, "AgeBand", "AgeBand", "50-59")
    abl = pd.DataFrame(m["ablation"])

    doc = new_document()
    doc.sections[0].top_margin = Inches(0.7)
    doc.sections[0].bottom_margin = Inches(0.7)
    add_page_number_footer(doc, "Executive Summary: Bank Customer Churn Risk Scoring")

    para(doc, "EXECUTIVE SUMMARY", bold=True, size=10.5, color=GREY, after=2)
    para(doc, "Predicting Which Bank Customers Are Likely to Leave", bold=True, size=22, color=NAVY, after=2)
    sub = "Briefing for government and supervisory stakeholders"
    if author:
        sub += f"  |  Prepared by {author}"
    para(doc, sub + f"  |  {date.today().strftime('%B %Y')}", size=10.5, color=GREY, after=10)

    doc.add_heading("Purpose", 2)
    para(doc, "Banks lose customers (\"churn\") without warning, which weakens revenue stability and competition in retail banking. "
              "This project builds an early-warning system that gives each customer a probability of leaving, explains the reasons "
              "in plain terms, and lets managers test retention actions before spending money on them.")

    doc.add_heading("Headline results", 2)
    table(doc, ["Measure", "Result"], [
        ("Customers analysed", f"{ds['n_customers']:,} retail customers (France, Germany, Spain)"),
        ("Customers who left", f"{ds['n_churned']:,} ({pct(ds['churn_rate'])})"),
        ("Prediction quality (ROC-AUC, 1.0 = perfect)", f"{tm['roc_auc']:.2f} on customers the model had never seen"),
        ("Of customers flagged as likely to leave", f"about {pct(tm['precision'], 0)} really do leave"),
        ("Of customers who actually leave", f"about {pct(tm['recall'], 0)} are flagged in advance"),
        ("Targeting efficiency", f"Contacting the riskiest 20% of customers reaches {pct(top2, 0)} of all leavers"),
    ], widths=[3.1, 3.4], align_right_from=9, font=10)

    doc.add_heading("What drives customers to leave", 2)
    bullets(doc, [
        f"**Life stage.** Churn peaks among customers in their 50s ({pct(ab50, 0)} leave) and is lowest among under-30s.",
        f"**Product relationship.** Customers with two products are the most loyal ({pct(p2)} leave) versus {pct(p1)} with one. "
        f"Very high product counts (three or four) show extremely high churn and warrant investigation.",
        f"**Engagement.** Inactive customers leave at {pct(a0)} compared with {pct(a1)} for active ones.",
        f"**Location.** German customers leave about twice as often ({pct(ge, 0)}) as French or Spanish customers.",
    ])

    doc.add_heading("What the system delivers", 2)
    bullets(doc, [
        "A **risk score** (0-100%) and a Low / Medium / High tier for every customer.",
        "A **plain-language explanation** of what raised or lowered each customer's score.",
        "A **scenario simulator** to estimate how re-engagement or product campaigns would change portfolio churn.",
        "An interactive **dashboard** for non-technical users, and documented methods for audit.",
    ])

    doc.add_heading("Safeguards and governance", 2)
    bullets(doc, [
        "**Transparency.** Every score can be decomposed into its drivers (SHAP analysis), supporting explanation and audit.",
        f"**Limited reliance on sensitive attributes.** Removing gender changes accuracy very little (ROC-AUC "
        f"{abl['roc_auc'].iloc[0]:.3f} to {abl['roc_auc'].iloc[1]:.3f}). Age is the strongest predictor; its use for marketing needs a documented justification.",
        "**Human oversight.** Scores are intended to prioritise retention outreach, not to deny products or change prices automatically.",
        "**Data protection.** Customer profiling for retention should be assessed against GDPR transparency and fairness requirements, "
        "and any extension towards credit or eligibility decisions would require a separate legal and fairness review.",
        "**Monitoring.** Track accuracy, calibration and group-level outcomes quarterly; retrain at least annually.",
    ])

    doc.add_heading("Recommendations", 2)
    bullets(doc, [
        "Pilot risk-based retention outreach on a randomly split customer group to measure the real (causal) benefit before wider roll-out.",
        "Review the products and service experience of customers holding three or more products.",
        "Prioritise re-engagement for inactive members and personal contact for customers aged 40-59 and in Germany.",
        "Set the flagging threshold from the retention budget: a lower threshold finds more leavers but contacts more customers who would have stayed.",
    ], style="List Number")

    para(doc, f"Note: results come from a single 2025 snapshot of {ds['n_customers']:,} customers and show associations, not proven causes. "
              f"Model: {best}, flag threshold {thr:.2f}. Full methods and figures are in the accompanying Research Paper.",
         italic=True, size=9, color=GREY)
    out = config.REPORT_DIR / "Executive_Summary.docx"
    doc.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="", help="name printed on the documents (optional)")
    args = ap.parse_args()
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    print("Created", build_paper(args.author))
    print("Created", build_summary(args.author))


if __name__ == "__main__":
    main()
