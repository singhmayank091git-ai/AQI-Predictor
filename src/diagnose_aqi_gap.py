"""
Diagnostic Script: AQI Calculator vs Model Training AQI Gap Analysis.

Checks whether the 3-pollutant CPCB AQI calculator (PM2.5, PM10, NO2)
aligns with the historical Kaggle AQI that our machine learning model was trained on.

Evaluates:
1. Bias (calc_aqi - Kaggle AQI) overall and across AQI bands, plus Pearson correlation.
2. Top 5 largest positive and negative differences with individual pollutant concentrations.
3. Model evaluation on test period (2019-01-01 to 2020-06-30):
   - Setup A: Original Kaggle AQI features (sanity check reproducing MAE ~ 29.8)
   - Setup B: Features built using calculated AQI (capped at 500)
   Both evaluated against the original Kaggle target (tomorrow's true AQI).
4. Summary conclusion on whether feeding calculated AQI hurts model accuracy.
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.aqi_calc import calculate_aqi
from src.advice import get_category
from src.features import make_training_table, FEATURE_COLUMNS


def run_diagnosis():
    """
    Execute full diagnosis comparing calculated AQI against Kaggle AQI.
    """
    data_path = ROOT_DIR / "data" / "processed" / "delhi_clean.csv"
    model_path = ROOT_DIR / "models" / "delhi_aqi_model.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {data_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at: {model_path}")

    # Load cleaned data with DatetimeIndex
    df = pd.read_csv(data_path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    # Calculate 3-pollutant AQI for every day in delhi_clean
    calc_aqi_series = []
    for _, row in df.iterrows():
        pollutants = {
            "PM2.5": row.get("PM2.5"),
            "PM10": row.get("PM10"),
            "NO2": row.get("NO2"),
        }
        res = calculate_aqi(pollutants, verbose=False)
        calc_aqi_series.append(res["aqi"] if res else np.nan)

    df_diag = df.copy()
    df_diag["calc_aqi"] = calc_aqi_series
    df_diag["diff"] = df_diag["calc_aqi"] - df_diag["AQI"]

    # Filter valid days where both calc_aqi and Kaggle AQI are present
    valid_df = df_diag.dropna(subset=["calc_aqi", "AQI"]).copy()

    # =========================================================================
    # PART 1: BIAS AND CORRELATION
    # =========================================================================
    print("=" * 75)
    print("PART 1: BIAS AND CORRELATION (CALCULATED AQI vs KAGGLE AQI)")
    print("=" * 75)

    overall_bias = valid_df["diff"].mean()
    correlation = valid_df["calc_aqi"].corr(valid_df["AQI"])

    print(f"Total days evaluated:               {len(valid_df)}")
    print(f"Overall average bias (calc - true): {overall_bias:+.2f} AQI points")
    print(f"Pearson correlation coefficient:    {correlation:.4f}")
    print("-" * 75)
    print(f"{'Kaggle AQI Band':<20} | {'Days':<8} | {'Avg Bias (calc - true)':<24} | {'Avg Calc':<10} | {'Avg True':<10}")
    print("-" * 75)

    bands = [
        ("0 - 100 (Good/Sati.)", 0, 100),
        ("101 - 200 (Moderate)", 101, 200),
        ("201 - 300 (Poor)", 201, 300),
        ("301 - 400 (Very Poor)", 301, 400),
        ("401 - 500 (Severe)", 401, 500),
    ]

    for label, lo, hi in bands:
        sub = valid_df[(valid_df["AQI"] >= lo) & (valid_df["AQI"] <= hi)]
        b = sub["diff"].mean() if len(sub) > 0 else 0.0
        avg_calc = sub["calc_aqi"].mean() if len(sub) > 0 else 0.0
        avg_true = sub["AQI"].mean() if len(sub) > 0 else 0.0
        print(f"{label:<20} | {len(sub):<8} | {b:+24.2f} | {avg_calc:<10.1f} | {avg_true:<10.1f}")

    # =========================================================================
    # PART 2: TOP 5 LARGEST POSITIVE & NEGATIVE DIFFERENCES
    # =========================================================================
    print("\n" + "=" * 75)
    print("PART 2: EXTREME DIFFERENCE DAYS (CALCULATED vs KAGGLE AQI)")
    print("=" * 75)

    cols_to_show = ["AQI", "calc_aqi", "diff", "PM2.5", "PM10", "NO2", "CO", "O3"]

    top_positive = valid_df.nlargest(5, "diff")[cols_to_show].reset_index()
    print("\n[A] Top 5 Largest POSITIVE Differences (Calculator much HIGHER than Kaggle):")
    print(f"{'Date':<12} | {'True AQI':<8} | {'Calc AQI':<8} | {'Diff':<8} | {'PM2.5':<8} | {'PM10':<8} | {'NO2':<7} | {'CO':<6} | {'O3':<6}")
    print("-" * 75)
    for _, r in top_positive.iterrows():
        d_str = r["Date"].strftime("%Y-%m-%d")
        print(f"{d_str:<12} | {r['AQI']:<8.0f} | {r['calc_aqi']:<8.0f} | {r['diff']:<+8.0f} | {r['PM2.5']:<8.1f} | {r['PM10']:<8.1f} | {r['NO2']:<7.1f} | {r['CO']:<6.2f} | {r['O3']:<6.1f}")

    top_negative = valid_df.nsmallest(5, "diff")[cols_to_show].reset_index()
    print("\n[B] Top 5 Largest NEGATIVE Differences (Calculator much LOWER than Kaggle):")
    print(f"{'Date':<12} | {'True AQI':<8} | {'Calc AQI':<8} | {'Diff':<8} | {'PM2.5':<8} | {'PM10':<8} | {'NO2':<7} | {'CO':<6} | {'O3':<6}")
    print("-" * 75)
    for _, r in top_negative.iterrows():
        d_str = r["Date"].strftime("%Y-%m-%d")
        print(f"{d_str:<12} | {r['AQI']:<8.0f} | {r['calc_aqi']:<8.0f} | {r['diff']:<+8.0f} | {r['PM2.5']:<8.1f} | {r['PM10']:<8.1f} | {r['NO2']:<7.1f} | {r['CO']:<6.2f} | {r['O3']:<6.1f}")

    # =========================================================================
    # PART 3: THE KEY TEST (FEATURE TABLE A vs FEATURE TABLE B)
    # =========================================================================
    print("\n" + "=" * 75)
    print("PART 3: THE KEY TEST -- MODEL INFERENCE WITH CALCULATED AQI")
    print("=" * 75)
    print("Testing Delhi Random Forest model (models/delhi_aqi_model.joblib)")
    print("Test Period: 2019-01-01 to 2020-06-30")
    print("Target: Tomorrow's true Kaggle AQI (aligned on identical dates)\n")

    model = joblib.load(model_path)

    # (A) Original Feature Table (Kaggle AQI)
    table_A = make_training_table(df)
    test_A = table_A.loc["2019-01-01":"2020-06-30"]

    # (B) Feature Table with calc_aqi replacing AQI (capped at 500)
    df_B = df.copy()
    df_B["AQI"] = df_diag["calc_aqi"]  # Already capped at 500 by calculate_aqi
    table_B = make_training_table(df_B)
    test_B = table_B.loc["2019-01-01":"2020-06-30"]

    # Align on common dates (547 days)
    common_dates = test_A.index.intersection(test_B.index)
    aligned_A = test_A.loc[common_dates]
    aligned_B = test_B.loc[common_dates]

    # Ground truth target: Tomorrow's true Kaggle AQI from original table A
    y_true = aligned_A["target"]

    # Predictions
    preds_A = model.predict(aligned_A[FEATURE_COLUMNS])
    preds_B = model.predict(aligned_B[FEATURE_COLUMNS])

    # Metrics for A
    mae_A = mean_absolute_error(y_true, preds_A)
    rmse_A = np.sqrt(mean_squared_error(y_true, preds_A))
    cats_true = [get_category(val) for val in y_true]
    cats_pred_A = [get_category(val) for val in preds_A]
    cat_acc_A = np.mean([p == t for p, t in zip(cats_pred_A, cats_true)]) * 100

    # Metrics for B
    mae_B = mean_absolute_error(y_true, preds_B)
    rmse_B = np.sqrt(mean_squared_error(y_true, preds_B))
    cats_pred_B = [get_category(val) for val in preds_B]
    cat_acc_B = np.mean([p == t for p, t in zip(cats_pred_B, cats_true)]) * 100

    print(f"Evaluated Test Days: {len(common_dates)}")
    print("-" * 75)
    print(f"{'Feature Table Configuration':<35} | {'MAE':<8} | {'RMSE':<8} | {'Category Acc (%)':<16}")
    print("-" * 75)
    print(f"{'(A) Original Features (Kaggle AQI)':<35} | {mae_A:<8.2f} | {rmse_A:<8.2f} | {cat_acc_A:<16.1f}")
    print(f"{'(B) Calculated AQI Features (Our CPCB)':<35} | {mae_B:<8.2f} | {rmse_B:<8.2f} | {cat_acc_B:<16.1f}")
    print("-" * 75)
    diff_mae = mae_B - mae_A
    diff_rmse = rmse_B - rmse_A
    diff_cat = cat_acc_B - cat_acc_A
    print(f"{'Difference (B minus A)':<35} | {diff_mae:<+8.2f} | {diff_rmse:<+8.2f} | {diff_cat:<+16.1f}")
    print("=" * 75)

    # =========================================================================
    # PART 4: SUMMARY VERDICT
    # =========================================================================
    print("\nPART 4: SUMMARY VERDICT")
    print("-" * 75)
    if diff_mae <= 0:
        verdict = (
            f"Feeding calculated AQI did not make the model worse; in fact, the test MAE improved by "
            f"{abs(diff_mae):.2f} AQI points (from {mae_A:.2f} down to {mae_B:.2f}), RMSE improved by "
            f"{abs(diff_rmse):.2f} points, and category accuracy improved from {cat_acc_A:.1f}% to {cat_acc_B:.1f}%."
        )
    else:
        verdict = (
            f"Feeding calculated AQI increased the test MAE by {diff_mae:.2f} AQI points "
            f"(from {mae_A:.2f} to {mae_B:.2f})."
        )
    print(verdict)
    print("-" * 75)


if __name__ == "__main__":
    run_diagnosis()
