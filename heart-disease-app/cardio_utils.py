"""Helper functions shared by the Streamlit app, the tests and the final-testing script.

Keeping the logic here (and not inside app.py) makes it easy to test without opening a browser.
The model file `model.joblib` is the bundle saved by the 04 notebook:
    {"model": <fitted estimator>, "columns": [<13 feature names in training order>], "model_name": "..."}
"""
import os
import joblib
import numpy as np
import pandas as pd

# Same ranges that the data-cleaning rules used in the notebook.
RANGES = {
    "age": (18, 100),        # years
    "height": (130, 210),    # cm
    "weight": (30, 200),     # kg
    "ap_hi": (80, 250),      # systolic blood pressure
    "ap_lo": (40, 200),      # diastolic blood pressure
}
BMI_RANGE = (12, 60)
CHOICES = {
    "gender": (0, 1),            # 0 = female, 1 = male (as recoded in the notebook)
    "cholesterol": (1, 2, 3),    # 1 normal, 2 above normal, 3 well above normal
    "gluc": (1, 2, 3),
    "smoke": (0, 1),
    "alco": (0, 1),
    "active": (0, 1),
}
INPUT_KEYS = ["age", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
DEFAULT_COLUMNS = INPUT_KEYS + ["bmi", "pulse_pressure"]
THRESHOLD = 0.5


def load_bundle(path="model.joblib"):
    """Load the saved model bundle and check that it has the expected keys."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file '{path}' was not found. Run the 04 notebook and copy model.joblib next to app.py.")
    bundle = joblib.load(path)
    for key in ("model", "columns"):
        if key not in bundle:
            raise ValueError(f"model.joblib is missing the key '{key}'.")
    return bundle


def build_row(raw):
    """Return the 13 model features (11 inputs + BMI + pulse pressure) as a dict."""
    row = {k: raw[k] for k in INPUT_KEYS}
    row["bmi"] = raw["weight"] / (raw["height"] / 100) ** 2
    row["pulse_pressure"] = raw["ap_hi"] - raw["ap_lo"]
    return row


def validate(raw):
    """Return a list of readable error messages (an empty list means the input is valid)."""
    errors = []
    missing = [k for k in INPUT_KEYS if k not in raw or raw[k] is None]
    if missing:
        return [f"Missing value(s): {', '.join(missing)}"]
    for key, (lo, hi) in RANGES.items():
        if not lo <= raw[key] <= hi:
            errors.append(f"{key} must be between {lo} and {hi} (got {raw[key]}).")
    for key, allowed in CHOICES.items():
        if raw[key] not in allowed:
            errors.append(f"{key} must be one of {list(allowed)} (got {raw[key]}).")
    if not errors:
        if raw["ap_hi"] <= raw["ap_lo"]:
            errors.append("Systolic pressure (ap_hi) must be higher than diastolic pressure (ap_lo).")
        bmi = raw["weight"] / (raw["height"] / 100) ** 2
        if not BMI_RANGE[0] <= bmi <= BMI_RANGE[1]:
            errors.append(f"The BMI computed from height and weight ({bmi:.1f}) is outside {BMI_RANGE[0]}-{BMI_RANGE[1]}.")
    return errors


def to_frame(raw, columns=None):
    """One-row DataFrame with the columns in the exact order used during training."""
    columns = list(columns) if columns is not None else DEFAULT_COLUMNS
    row = build_row(raw)
    return pd.DataFrame([[row[c] for c in columns]], columns=columns).astype(float)


def predict_risk(bundle, raw):
    """Probability (0-1) that cardiovascular disease is present. Raises ValueError for invalid input."""
    errors = validate(raw)
    if errors:
        raise ValueError(" ".join(errors))
    X = to_frame(raw, bundle["columns"])
    return float(bundle["model"].predict_proba(X)[0, 1])


def risk_label(probability, threshold=THRESHOLD):
    return "Higher risk" if probability >= threshold else "Lower risk"


def explain(bundle, raw, top_k=6):
    """Top SHAP contributions for one patient, or None if SHAP is unavailable for this model."""
    try:
        import shap
        X = to_frame(raw, bundle["columns"])
        values = shap.TreeExplainer(bundle["model"]).shap_values(X)
        if isinstance(values, list):
            values = values[1]
        values = np.array(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        out = pd.DataFrame({"feature": X.columns, "value": X.iloc[0].values, "shap": values[0]})
        return out.reindex(out["shap"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)
    except Exception:
        return None
