"""
Demo Mode helpers: offline predictions for past dates in the held-out test period.

No Streamlit imports here, so this module can also be tested from the command line.
The model used is trained on 2015-2018 only, so the 2019-2020 test dates are unseen.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.advice import get_category
from src.features import FEATURE_COLUMNS_V3

TEST_CSV = ROOT_DIR / "data" / "processed" / "delhi_test_v3.csv"
MODEL_PATH = ROOT_DIR / "models" / "delhi_aqi_model_v3.joblib"
COLUMNS_JSON = ROOT_DIR / "models" / "feature_columns_v3.json"
TYPICAL_ERROR = 38  # from model_results_v3.csv, Random Forest, full test period


def load_demo_data():
    """Load the saved test rows and the 2015-2018 model. Returns (df, model)."""
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Demo data not found: {TEST_CSV}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Demo model not found: {MODEL_PATH}")

    with open(COLUMNS_JSON) as f:
        saved_cols = json.load(f)
    if saved_cols != FEATURE_COLUMNS_V3:
        raise ValueError("FEATURE_COLUMNS_V3 does not match models/feature_columns_v3.json")

    df = pd.read_csv(TEST_CSV, index_col="Date", parse_dates=True).sort_index()
    needed = FEATURE_COLUMNS_V3 + ["target_level"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Demo data is missing columns: {missing}")

    model = joblib.load(MODEL_PATH)
    return df, model


def _predict_delta(model, rows_df):
    """Model predicts the daily change. Returns an array of deltas."""
    X = rows_df[FEATURE_COLUMNS_V3].astype(float)
    return model.predict(X)


def demo_predict(row, model):
    """
    Predict next-day AQI for one test row.

    row: one row of the test table (a pandas Series with the v3 columns).
    Returns a dict with the AQI on that day, the predicted and actual next-day AQI,
    their categories and the absolute error.
    """
    aqi_on_day = int(round(float(row["aqi_today"])))
    x = pd.DataFrame([row[FEATURE_COLUMNS_V3].astype(float).values],
                     columns=FEATURE_COLUMNS_V3)
    delta = float(model.predict(x)[0])
    predicted = int(np.clip(round(float(row["aqi_today"]) + delta), 0, 500))
    actual = int(round(float(row["target_level"])))
    return {
        "aqi_on_day": aqi_on_day,
        "predicted": predicted,
        "actual": actual,
        "predicted_category": get_category(predicted),
        "actual_category": get_category(actual),
        "abs_error": abs(predicted - actual),
    }


def nearest_date(df, chosen):
    """Return the table date closest to `chosen` (a date or string)."""
    ts = pd.Timestamp(chosen)
    pos = df.index.get_indexer([ts], method="nearest")[0]
    return df.index[pos]


def demo_series(df, model, center, days=14):
    """
    Predicted vs actual next-day AQI for a window of `days` around `center`.
    Returns a DataFrame indexed by date with columns: predicted, actual.
    """
    center = pd.Timestamp(center)
    half = pd.Timedelta(days=days // 2)
    window = df.loc[center - half: center + half]
    deltas = _predict_delta(model, window)
    predicted = np.clip(np.round(window["aqi_today"].values + deltas), 0, 500).astype(int)
    actual = np.round(window["target_level"].values).astype(int)
    return pd.DataFrame({"predicted": predicted, "actual": actual}, index=window.index)


if __name__ == "__main__":
    df, model = load_demo_data()
    print(f"Test rows: {len(df)}  ({df.index.min().date()} to {df.index.max().date()})")
    day = nearest_date(df, "2019-06-15")
    print(f"Chosen date: {day.date()}")
    print(demo_predict(df.loc[day], model))
    print(demo_series(df, model, day).head())