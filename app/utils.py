"""
SignalRetain inference helpers: load trained artifacts and score single or
batch subscriber records cleanly.
"""

import os
import pickle

import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
TRANSFORMER_PATH = os.path.join(APP_DIR, "transformer.pkl")


def load_artifacts():
    """Load the fitted preprocessing pipeline and model from disk."""
    with open(TRANSFORMER_PATH, "rb") as f:
        transformer = pickle.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return transformer, model


def _expected_columns(transformer) -> list[str]:
    """Extract all input feature names expected by the fitted ColumnTransformer."""
    cols: list[str] = []
    for _, _, transformer_cols in transformer.transformers_:
        cols.extend(transformer_cols)
    return cols


def customer_dict_to_dataframe(customer: dict) -> pd.DataFrame:
    """Convert a single customer's raw JSON fields into a one-row DataFrame."""
    row = dict(customer)
    row.pop("customerID", None)

    df = pd.DataFrame([row])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return df


def predict_churn(customer: dict, transformer, model):
    """Run inference for a single customer dict.

    Returns (churn_probability: float, churn_prediction: 'Yes'/'No').
    """
    df = customer_dict_to_dataframe(customer)

    for col in _expected_columns(transformer):
        if col not in df.columns:
            df[col] = None

    transformed = transformer.transform(df)
    probability = float(model.predict_proba(transformed)[0, 1])
    prediction = "Yes" if probability >= 0.5 else "No"

    return probability, prediction


def batch_predict_churn(df: pd.DataFrame, transformer, model) -> pd.DataFrame:
    """Score an entire DataFrame of subscriber records at once.

    Appends churn_probability, churn_prediction, and risk_tier columns.
    """
    scored = df.copy()
    if len(scored.columns) > 0 and str(scored.columns[0]).startswith("Unnamed"):
        scored = scored.drop(columns=[scored.columns[0]])

    features = scored.copy()
    for drop_col in ("customerID", "Churn"):
        if drop_col in features.columns:
            features = features.drop(columns=[drop_col])

    # Engineer tenure_years / spend_per_month if caller provided raw columns only
    if "TotalCharges" in features.columns:
        features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
    if "tenure_years" not in features.columns and "tenure" in features.columns:
        features["tenure_years"] = pd.to_numeric(features["tenure"], errors="coerce") / 12.0
    if (
        "spend_per_month" not in features.columns
        and "TotalCharges" in features.columns
        and "tenure" in features.columns
    ):
        tenure_num = pd.to_numeric(features["tenure"], errors="coerce")
        monthly_fallback = (
            pd.to_numeric(features["MonthlyCharges"], errors="coerce")
            if "MonthlyCharges" in features.columns
            else 0.0
        )
        features["spend_per_month"] = (features["TotalCharges"] / tenure_num.replace(0, pd.NA)).fillna(
            monthly_fallback
        )

    for col in _expected_columns(transformer):
        if col not in features.columns:
            features[col] = None

    transformed = transformer.transform(features)
    probabilities = model.predict_proba(transformed)[:, 1]
    predictions = ["Yes" if p >= 0.5 else "No" for p in probabilities]
    risk_tiers = ["CRITICAL" if p >= 0.70 else ("ELEVATED" if p >= 0.40 else "LOW") for p in probabilities]

    scored["churn_probability"] = [round(float(p), 4) for p in probabilities]
    scored["churn_prediction"] = predictions
    scored["risk_tier"] = risk_tiers
    return scored
