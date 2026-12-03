"""Shared preprocessing / feature engineering used by training AND the Streamlit app."""
import numpy as np
import pandas as pd

RAW_FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

FEATURE_COLUMNS = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary",
    "BalanceSalaryRatio", "ProductDensity", "EngagementProduct", "AgeTenure",
    "Geography_Germany", "Geography_Spain", "Gender_Male",
]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model-ready feature matrix (fixed column order) from raw customer columns."""
    d = df.copy()
    d["BalanceSalaryRatio"] = d["Balance"] / (d["EstimatedSalary"] + 1.0)
    d["ProductDensity"] = d["NumOfProducts"] / (d["Tenure"] + 1.0)
    d["EngagementProduct"] = d["IsActiveMember"] * d["NumOfProducts"]
    d["AgeTenure"] = d["Age"] * d["Tenure"]
    d["Geography_Germany"] = (d["Geography"] == "Germany").astype(int)
    d["Geography_Spain"] = (d["Geography"] == "Spain").astype(int)
    d["Gender_Male"] = (d["Gender"] == "Male").astype(int)
    return d[FEATURE_COLUMNS].astype(float)


def load_clean(path: str) -> pd.DataFrame:
    """Load CSV, drop non-informative columns, handle missing values."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["Year", "CustomerId", "Surname"] if c in df.columns])
    num = df.select_dtypes(include=np.number).columns
    df[num] = df[num].fillna(df[num].median())
    for c in df.select_dtypes(exclude=np.number).columns:
        df[c] = df[c].fillna(df[c].mode()[0])
    return df.drop_duplicates().reset_index(drop=True)
