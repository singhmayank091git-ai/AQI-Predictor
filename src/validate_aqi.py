"""
Validation Script: CPCB AQI Calculation vs Kaggle/CPCB Ground Truth.

Runs on historical cleaned Delhi data (data/processed/delhi_clean.csv) and compares
calculated AQI against the reported AQI for all days where AQI <= 500.

Compares two configurations:
(a) All six pollutants: PM2.5, PM10, NO2, SO2, CO, O3
(b) Three core pollutants: PM2.5, PM10, NO2
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.aqi_calc import calculate_aqi
from src.advice import get_category


def run_aqi_validation(data_path: Path = None):
    """
    Run validation of calculated AQI against recorded CPCB AQI from Kaggle dataset.

    Parameters:
    -----------
    data_path : Path, optional
        Path to delhi_clean.csv. Defaults to data/processed/delhi_clean.csv.
    """
    if data_path is None:
        data_path = ROOT_DIR / "data" / "processed" / "delhi_clean.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned Delhi dataset not found at: {data_path}")

    # 1. Load dataset
    df = pd.read_csv(data_path)
    total_rows = len(df)

    # 2. Filter rows: valid AQI <= 500 (per CPCB scale limit)
    valid_mask = df["AQI"].notna() & (df["AQI"] <= 500)
    df_eval = df[valid_mask].copy()
    eval_count = len(df_eval)

    print("=" * 65)
    print("CPCB AQI CALCULATOR VALIDATION REPORT (DELHI HISTORICAL DATA)")
    print("=" * 65)
    print(f"Total records in dataset:        {total_rows}")
    print(f"Evaluated records (AQI <= 500):  {eval_count} ({eval_count/total_rows*100:.1f}%)")
    print(f"Excluded records (AQI > 500):    {total_rows - eval_count}")
    print("-" * 65)

    # Containers for metrics
    # Version (a): All 6 pollutants
    errors_a = []
    within_10_a = 0
    same_cat_a = 0
    valid_days_a = 0
    dominant_counts_a = {}

    # Version (b): PM2.5, PM10, NO2 only
    errors_b = []
    within_10_b = 0
    same_cat_b = 0
    valid_days_b = 0
    dominant_counts_b = {}

    for _, row in df_eval.iterrows():
        true_aqi = row["AQI"]
        true_cat = get_category(true_aqi)

        # Version (a): All 6 pollutants
        dict_a = {
            "PM2.5": row["PM2.5"],
            "PM10": row["PM10"],
            "NO2": row["NO2"],
            "SO2": row["SO2"],
            "CO": row["CO"],
            "O3": row["O3"],
        }
        res_a = calculate_aqi(dict_a, verbose=False)
        if res_a is not None:
            valid_days_a += 1
            calc_aqi_a = res_a["aqi"]
            calc_cat_a = res_a["category"]
            dom_a = res_a["dominant_pollutant"]

            err_a = abs(calc_aqi_a - true_aqi)
            errors_a.append(err_a)
            if err_a <= 10:
                within_10_a += 1
            if calc_cat_a == true_cat:
                same_cat_a += 1
            dominant_counts_a[dom_a] = dominant_counts_a.get(dom_a, 0) + 1

        # Version (b): PM2.5, PM10, NO2 only
        dict_b = {
            "PM2.5": row["PM2.5"],
            "PM10": row["PM10"],
            "NO2": row["NO2"],
        }
        res_b = calculate_aqi(dict_b, verbose=False)
        if res_b is not None:
            valid_days_b += 1
            calc_aqi_b = res_b["aqi"]
            calc_cat_b = res_b["category"]
            dom_b = res_b["dominant_pollutant"]

            err_b = abs(calc_aqi_b - true_aqi)
            errors_b.append(err_b)
            if err_b <= 10:
                within_10_b += 1
            if calc_cat_b == true_cat:
                same_cat_b += 1
            dominant_counts_b[dom_b] = dominant_counts_b.get(dom_b, 0) + 1

    # Print results for Version (a)
    mae_a = sum(errors_a) / len(errors_a) if errors_a else 0.0
    pct_within_10_a = (within_10_a / valid_days_a * 100) if valid_days_a else 0.0
    pct_same_cat_a = (same_cat_a / valid_days_a * 100) if valid_days_a else 0.0

    print("\n(a) ALL SIX POLLUTANTS (PM2.5, PM10, NO2, SO2, CO, O3):")
    print(f"  Valid calculated days:         {valid_days_a} / {eval_count}")
    print(f"  Mean Absolute Error (MAE):     {mae_a:.2f} AQI points")
    print(f"  Days within +/- 10 AQI points: {within_10_a} / {valid_days_a} ({pct_within_10_a:.1f}%)")
    print(f"  Exact category agreement:      {same_cat_a} / {valid_days_a} ({pct_same_cat_a:.1f}%)")
    print("  Dominant pollutants observed:   " + ", ".join(f"{k}: {v}" for k, v in dominant_counts_a.items()))

    # Print results for Version (b)
    mae_b = sum(errors_b) / len(errors_b) if errors_b else 0.0
    pct_within_10_b = (within_10_b / valid_days_b * 100) if valid_days_b else 0.0
    pct_same_cat_b = (same_cat_b / valid_days_b * 100) if valid_days_b else 0.0

    print("\n(b) THREE CORE POLLUTANTS (PM2.5, PM10, NO2):")
    print(f"  Valid calculated days:         {valid_days_b} / {eval_count}")
    print(f"  Mean Absolute Error (MAE):     {mae_b:.2f} AQI points")
    print(f"  Days within +/- 10 AQI points: {within_10_b} / {valid_days_b} ({pct_within_10_b:.1f}%)")
    print(f"  Exact category agreement:      {same_cat_b} / {valid_days_b} ({pct_same_cat_b:.1f}%)")
    print("  Dominant pollutants observed:   " + ", ".join(f"{k}: {v}" for k, v in dominant_counts_b.items()))

    print("=" * 65)
    return {
        "version_a": {
            "mae": mae_a,
            "within_10_pct": pct_within_10_a,
            "category_acc_pct": pct_same_cat_a,
            "valid_days": valid_days_a,
        },
        "version_b": {
            "mae": mae_b,
            "within_10_pct": pct_within_10_b,
            "category_acc_pct": pct_same_cat_b,
            "valid_days": valid_days_b,
        },
    }


if __name__ == "__main__":
    run_aqi_validation()
