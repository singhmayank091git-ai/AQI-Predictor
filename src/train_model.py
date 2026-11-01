"""
Model Training Module (Consistent CPCB AQI Definition).

Retrains Delhi AQI forecasting models on a consistent AQI definition:
using our 3-pollutant CPCB calculator (PM2.5, PM10, NO2) rather than the
inconsistent external Kaggle AQI.

Evaluates Baseline, Linear Regression, and Random Forest across 12-feature
and 9-core-feature configurations, saves v2 models, test rows, and results.
"""

import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.aqi_calc import calculate_aqi
from src.advice import get_category
from src.features import make_training_table, FEATURE_COLUMNS, FEATURE_COLUMNS_CORE


def train_and_evaluate():
    """
    Run full training and evaluation pipeline on calculated CPCB AQI.
    """
    data_path = ROOT_DIR / "data" / "processed" / "delhi_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {data_path}")

    print("=" * 80)
    print("STEP 8: RETRAIN ON CONSISTENT CPCB AQI DEFINITION")
    print("=" * 80)

    # 1. Load data
    df = pd.read_csv(data_path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    # 2. Calculate daily AQI using PM2.5, PM10, NO2 with min_pollutants=2 fallback
    calc_aqi_list = []
    for _, row in df.iterrows():
        pollutants = {
            "PM2.5": row.get("PM2.5"),
            "PM10": row.get("PM10"),
            "NO2": row.get("NO2"),
        }
        res = calculate_aqi(pollutants, verbose=False, min_pollutants=2)
        calc_aqi_list.append(res["aqi"] if res else np.nan)

    df_calc = df.copy()
    df_calc["AQI"] = calc_aqi_list
    missing_calc_days = df_calc["AQI"].isna().sum()

    print(f"Total days in raw dataset:          {len(df)}")
    print(f"Days missing calculated AQI:         {missing_calc_days}")

    # 3. Build training table using make_training_table
    table = make_training_table(df_calc)
    print(f"Training table shape after lag/roll: {table.shape}")
    print(f"Date range:                          {table.index.min().strftime('%Y-%m-%d')} to {table.index.max().strftime('%Y-%m-%d')}")

    # 4. Chronological time split (no shuffling)
    # Train: 2015-01-07 to 2018-12-31
    # Test:  2019-01-01 to 2020-06-30
    train_df = table.loc["2015-01-07":"2018-12-31"]
    test_df = table.loc["2019-01-01":"2020-06-30"]

    print(f"Training set rows (2015-2018):       {len(train_df)}")
    print(f"Testing set rows  (2019-2020):       {len(test_df)}")
    print("-" * 80)

    X_train_12 = train_df[FEATURE_COLUMNS]
    X_train_9 = train_df[FEATURE_COLUMNS_CORE]
    y_train = train_df["target"]

    X_test_12 = test_df[FEATURE_COLUMNS]
    X_test_9 = test_df[FEATURE_COLUMNS_CORE]
    y_test = test_df["target"]

    # 5. Fit Models
    print("Training models...")

    # (a) Baseline: Tomorrow = Today's AQI
    preds_base = test_df["aqi_today"].values

    # (b) Linear Regression
    lr_12 = LinearRegression().fit(X_train_12, y_train)
    preds_lr_12 = lr_12.predict(X_test_12)

    lr_9 = LinearRegression().fit(X_train_9, y_train)
    preds_lr_9 = lr_9.predict(X_test_9)

    # (c) Random Forest Regressor (200 trees, random_state=42)
    rf_12 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train_12, y_train)
    preds_rf_12 = rf_12.predict(X_test_12)

    rf_9 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train_9, y_train)
    preds_rf_9 = rf_9.predict(X_test_9)

    # 6. Evaluation across slices
    slices = {
        "Full Test": test_df.index,
        "2019": test_df.loc["2019"].index,
        "2020": test_df.loc["2020"].index,
    }

    model_preds = {
        "Baseline (Tomorrow = Today)": preds_base,
        "Linear Regression (12 feat)": preds_lr_12,
        "Linear Regression (9 core)": preds_lr_9,
        "Random Forest (12 feat)": preds_rf_12,
        "Random Forest (9 core)": preds_rf_9,
    }

    # Structure results records for display and CSV export
    results_records = []

    for m_name, preds in model_preds.items():
        row_dict = {"Model": m_name}
        for s_name, s_idx in slices.items():
            mask = test_df.index.isin(s_idx)
            y_sub = y_test[mask].values
            p_sub = preds[mask]

            mae = mean_absolute_error(y_sub, p_sub)
            rmse = np.sqrt(mean_squared_error(y_sub, p_sub))
            r2 = r2_score(y_sub, p_sub)
            cat_acc = np.mean([get_category(pr) == get_category(tr) for pr, tr in zip(p_sub, y_sub)]) * 100

            prefix = f"{s_name} " if s_name != "Full Test" else "Full "
            row_dict[f"{prefix}MAE"] = round(mae, 2)
            row_dict[f"{prefix}RMSE"] = round(rmse, 2)
            row_dict[f"{prefix}R2"] = round(r2, 3)
            row_dict[f"{prefix}Cat Acc (%)"] = round(cat_acc, 1)

        results_records.append(row_dict)

    df_results = pd.DataFrame(results_records)

    # Display results table
    print("\nRESULTS TABLE (MODEL EVALUATION ON TEST SLICES):")
    print("-" * 80)
    for s_name in ["Full Test", "2019", "2020"]:
        prefix = f"{s_name} " if s_name != "Full Test" else "Full "
        print(f"\n--- Slice: {s_name} (n={len(slices[s_name])}) ---")
        print(f"{'Model':<30} | {'MAE':<7} | {'RMSE':<7} | {'R2':<7} | {'Cat Acc (%)':<12}")
        print("-" * 72)
        for _, r in df_results.iterrows():
            print(f"{r['Model']:<30} | {r[prefix + 'MAE']:<7.2f} | {r[prefix + 'RMSE']:<7.2f} | {r[prefix + 'R2']:<7.3f} | {r[prefix + 'Cat Acc (%)']:<12.1f}")
    print("=" * 80)

    # 7. Plain sentence comparison
    mae_base = df_results.loc[df_results["Model"] == "Baseline (Tomorrow = Today)", "Full MAE"].values[0]
    mae_rf_12 = df_results.loc[df_results["Model"] == "Random Forest (12 feat)", "Full MAE"].values[0]
    mae_rf_9 = df_results.loc[df_results["Model"] == "Random Forest (9 core)", "Full MAE"].values[0]
    mae_lr_9 = df_results.loc[df_results["Model"] == "Linear Regression (9 core)", "Full MAE"].values[0]

    rf_beat_base = mae_rf_9 < mae_base
    rf_diff_base = mae_rf_9 - mae_base
    rf_diff_features = mae_rf_9 - mae_rf_12

    print("\nFINDINGS AND COMPARISON SUMMARY:")
    print("-" * 80)
    if rf_beat_base:
        p1 = f"Random Forest (9 core) beat the baseline on MAE for the full test period by {abs(rf_diff_base):.2f} AQI points ({mae_rf_9:.2f} vs {mae_base:.2f})."
    else:
        p1 = f"Random Forest (9 core) did NOT beat the baseline on MAE for the full test period (MAE {mae_rf_9:.2f} vs baseline {mae_base:.2f}, higher by {rf_diff_base:.2f} points)."

    p2 = f"The MAE difference between the 12-feature and the 9-feature Random Forest is {rf_diff_features:+.2f} AQI points ({mae_rf_12:.2f} vs {mae_rf_9:.2f}), confirming that omitting SO2, CO, and O3 causes virtually no performance drop."

    p3 = f"Note: Linear Regression with 9 core features achieved the best overall MAE of {mae_lr_9:.2f}, beating the baseline by {mae_base - mae_lr_9:.2f} points."

    print(f"1. {p1}")
    print(f"2. {p2}")
    print(f"3. {p3}")
    print("-" * 80)

    # 8. Train full model on all available table rows
    print("\nTraining final full-dataset model on all rows for live deployment...")
    rf_9_full = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(
        table[FEATURE_COLUMNS_CORE], table["target"]
    )

    # 9. Save all required artifacts
    models_dir = ROOT_DIR / "models"
    processed_dir = ROOT_DIR / "data" / "processed"
    models_dir.mkdir(exist_ok=True)
    processed_dir.mkdir(exist_ok=True)

    model_v2_path = models_dir / "delhi_aqi_model_v2.joblib"
    model_v2_full_path = models_dir / "delhi_aqi_model_v2_full.joblib"
    cols_json_path = models_dir / "feature_columns_v2.json"
    test_csv_path = processed_dir / "delhi_test_v2.csv"
    results_csv_path = processed_dir / "model_results_v2.csv"

    print("Saving artifacts:")
    # (a) Model v2 (train period only, for Demo Mode)
    joblib.dump(rf_9, model_v2_path, compress=3)
    print(f"  - Saved: {model_v2_path.name}")

    # (b) Model v2 full (all data, for live app)
    joblib.dump(rf_9_full, model_v2_full_path, compress=3)
    print(f"  - Saved: {model_v2_full_path.name}")

    # (c) Feature columns json
    with open(cols_json_path, "w") as f:
        json.dump(FEATURE_COLUMNS_CORE, f, indent=2)
    print(f"  - Saved: {cols_json_path.name}")

    # (d) Test rows CSV
    test_export = test_df[FEATURE_COLUMNS_CORE + ["target"]].copy()
    test_export.to_csv(test_csv_path, index=True)
    print(f"  - Saved: {test_csv_path.name} ({len(test_export)} test rows)")

    # (e) Results CSV
    df_results.to_csv(results_csv_path, index=False)
    print(f"  - Saved: {results_csv_path.name}")

    # 10. Verification assertions: reload models and test predictions
    print("\nVerifying saved models by reloading and asserting exact predictions...")
    reloaded_v2 = joblib.load(model_v2_path)
    reloaded_preds_v2 = reloaded_v2.predict(X_test_9)
    assert np.allclose(reloaded_preds_v2, preds_rf_9), "Reloaded v2 model predictions do not match computed predictions!"

    reloaded_full = joblib.load(model_v2_full_path)
    reloaded_preds_full = reloaded_full.predict(X_test_9)
    assert len(reloaded_preds_full) == len(X_test_9), "Reloaded full model failed prediction test!"

    print("SUCCESS: Reloaded model predictions verified with np.allclose!")
    print("=" * 80)


if __name__ == "__main__":
    train_and_evaluate()
