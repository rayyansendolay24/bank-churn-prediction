"""Central configuration: paths, constants and the chart palette."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "European_Bank.csv"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
SCORES_PATH = OUTPUT_DIR / "customer_risk_scores.csv"
TEST_PRED_PATH = OUTPUT_DIR / "test_predictions.csv"
IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
SHAP_PATH = OUTPUT_DIR / "shap_importance.csv"
COMPARISON_PATH = OUTPUT_DIR / "model_comparison.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET = "Exited"
# Non-informative columns removed before modelling (Year is constant = 2025).
DROP_COLS = ["Year", "CustomerId", "Surname"]
RAW_FEATURES = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
GEOGRAPHIES = ["France", "Germany", "Spain"]
GENDERS = ["Female", "Male"]

# Categorical palette (validated reference palette, light mode, fixed order).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

# Semantic colours used consistently everywhere: retained = blue, churned = orange.
C_RETAINED = BLUE
C_CHURN = ORANGE

# Chart chrome
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

# Sequential blue ramp (light -> dark)
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
