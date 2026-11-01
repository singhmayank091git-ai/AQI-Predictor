"""
Final Model Training Module (Step 9).

Trains and exports the production v3 Delhi AQI forecasting models using:
- 19 features (9 core pollution/calendar features + 5 today weather + 5 tomorrow weather)
- Calculated CPCB AQI definition throughout (PM2.5, PM10, NO2 only)
- Delta target modeling (learning the daily AQI change)
- Prediction formula: clip(aqi_today + predicted_delta, 0, 500)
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
from src.features import (
    FEATURE_COLUMNS_V3,
    make_training_table_v3,
)


def train_final():
    """
    Execute final model v3 training, evaluation, artifact export, and verification.
    """
    clean_path = ROOT_DIR / "data" / "processed" / "delhi_clean.csv"
    weather_path = ROOT_DIR / "data" / "processed" / "delhi_weather_daily.csv"

    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned pollution dataset not found at {clean_path}")
    if not weather_path.exists():
        raise FileNotFoundError(f"Daily weather dataset not found at {weather_path}")

    print("=" * 85)
    print("STEP 9: FINAL PRODUCTION MODEL v3 (19 FEATURES + DELTA TARGET)")
    print("=" * 85)

    # 1. Load data
    df_clean = pd.read_csv(clean_path, parse_dates=["Date"]).set_index("Date").sort_index()
    df_weather = pd.read_csv(weather_path, parse_dates=["Date"]).set_index("Date").sort_index()

    # 2. Calculate daily AQI using PM2.5, PM10, NO2 with min_pollutants=2 fallback
    calc_aqi_list = []
    for _, row in df_clean.iterrows():
        pollutants = {
            "PM2.5": row.get("PM2.5"),
            "PM10": row.get("PM10"),
            "NO2": row.get("NO2"),
        }
        res = calculate_aqi(pollutants, verbose=False, min_pollutants=2)
        calc_aqi_list.append(res["aqi"] if res else np.nan)

    df_clean["AQI"] = calc_aqi_list

    # 3. Build v3 training table (19 features + target_level + target_delta)
    table_v3 = make_training_table_v3(df_clean, df_weather)
    print(f"Total training table rows:         {len(table_v3)}")
    print(f"Date range:                        {table_v3.index.min().strftime('%Y-%m-%d')} to {table_v3.index.max().strftime('%Y-%m-%d')}")
    print(f"Features:                          {len(FEATURE_COLUMNS_V3)} features in FEATURE_COLUMNS_V3")

    # 4. Chronological time split
    train_df = table_v3.loc["2015-01-07":"2018-12-31"]
    test_df = table_v3.loc["2019-01-01":"2020-06-30"]

    print(f"Training set rows (2015-2018):      {len(train_df)}")
    print(f"Testing set rows  (2019-2020):      {len(test_df)}")
    print("-" * 85)

    X_train = train_df[FEATURE_COLUMNS_V3]
    y_train_delta = train_df["target_delta"].values

    X_test = test_df[FEATURE_COLUMNS_V3]
    y_test_level = test_df["target_level"].values
    aqi_today_test = test_df["aqi_today"].values

    # 5. Model training
    print("Fitting models on delta target (y = tomorrow_AQI - today_AQI)...")

    # Baseline: tomorrow = today's AQI
    preds_base = aqi_today_test

    # Linear Regression (delta target)
    lr_delta = LinearRegression().fit(X_train, y_train_delta)
    preds_lr_delta = lr_delta.predict(X_test)
    preds_lr_level = np.clip(aqi_today_test + preds_lr_delta, 0, 500)

    # Random Forest Regressor (delta target, 200 trees, random_state=42)
    rf_delta = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train, y_train_delta)
    preds_rf_delta = rf_delta.predict(X_test)
    preds_rf_level = np.clip(aqi_today_test + preds_rf_delta, 0, 500)

    models_evaluated = {
        "Baseline (Tomorrow = Today)": preds_base,
        "Linear Regression (delta)": preds_lr_level,
        "Random Forest (delta)": preds_rf_level,
    }

    # 6. Evaluation across slices
    slices = {
        "Full Test Period (n=547)": test_df.index,
        "2019 Only (n=365)": test_df.loc["2019"].index,
        "2020 Only (n=182)": test_df.loc["2020"].index,
    }

    results_rows = []
    print("\nRESULTS TABLE (ALL PREDICTIONS CLIPPED TO [0, 500]):")
    print("=" * 85)

    for s_name, s_idx in slices.items():
        print(f"\n--- Slice: {s_name} ---")
        print(f"{'Model':<30} | {'MAE':<7} | {'RMSE':<7} | {'R2':<7} | {'Cat Acc (%)':<12} | {'Bias':<8}")
        print("-" * 80)
        mask = test_df.index.isin(s_idx)
        y_slice = y_test_level[mask]

        for m_name, preds in models_evaluated.items():
            p_slice = preds[mask]
            mae = mean_absolute_error(y_slice, p_slice)
            rmse = np.sqrt(mean_squared_error(y_slice, p_slice))
            r2 = r2_score(y_slice, p_slice)
            cat_acc = np.mean([get_category(pr) == get_category(tr) for pr, tr in zip(p_slice, y_slice)]) * 100
            bias = np.mean(p_slice - y_slice)

            print(f"{m_name:<30} | {mae:<7.2f} | {rmse:<7.2f} | {r2:<7.3f} | {cat_acc:<12.1f} | {bias:+8.2f}")

            # Store for CSV
            results_rows.append({
                "Slice": s_name,
                "Model": m_name,
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "R2": round(r2, 3),
                "Category_Accuracy_Pct": round(cat_acc, 1),
                "Bias": round(bias, 2),
            })

    print("=" * 85)

    # Sanity check: Random Forest full-test MAE should be about 38 (Step 8d was 38.37)
    full_rf_mae = mean_absolute_error(y_test_level, preds_rf_level)
    print(f"\nSANITY CHECK:")
    if abs(full_rf_mae - 38.37) < 0.5:
        print(f"  -> PASSED: Random Forest full-test MAE is {full_rf_mae:.2f} (matches Step 8d expectation ~38.37).")
    else:
        print(f"  -> WARNING: Random Forest full-test MAE is {full_rf_mae:.2f} (differs from Step 8d 38.37 by {full_rf_mae - 38.37:+.2f}).")

    # 7. Train full model on all 1,943 rows for live deployment
    print("\nTraining final full-dataset Random Forest model on all available rows...")
    X_full = table_v3[FEATURE_COLUMNS_V3]
    y_full_delta = table_v3["target_delta"].values
    rf_v3_full = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_full, y_full_delta)

    # 8. Save artifacts
    models_dir = ROOT_DIR / "models"
    processed_dir = ROOT_DIR / "data" / "processed"
    models_dir.mkdir(exist_ok=True)
    processed_dir.mkdir(exist_ok=True)

    model_v3_path = models_dir / "delhi_aqi_model_v3.joblib"
    model_v3_full_path = models_dir / "delhi_aqi_model_v3_full.joblib"
    cols_json_path = models_dir / "feature_columns_v3.json"
    test_csv_path = processed_dir / "delhi_test_v3.csv"
    results_csv_path = processed_dir / "model_results_v3.csv"

    print("\nSaving production artifacts:")
    # (a) Model v3 (train period only, for Demo Mode)
    joblib.dump(rf_delta, model_v3_path, compress=3)
    print(f"  - Saved: {model_v3_path.name}")

    # (b) Model v3 full (all data, for live app)
    joblib.dump(rf_v3_full, model_v3_full_path, compress=3)
    print(f"  - Saved: {model_v3_full_path.name}")

    # (c) Feature columns json (19 names in order)
    with open(cols_json_path, "w") as f:
        json.dump(FEATURE_COLUMNS_V3, f, indent=2)
    print(f"  - Saved: {cols_json_path.name}")

    # (d) Test rows CSV (19 features, target_level, target_delta, Date index)
    test_export = test_df[FEATURE_COLUMNS_V3 + ["target_level", "target_delta"]].copy()
    test_export.to_csv(test_csv_path, index=True)
    print(f"  - Saved: {test_csv_path.name} ({len(test_export)} rows)")

    # (e) Results CSV
    df_results = pd.DataFrame(results_rows)
    df_results.to_csv(results_csv_path, index=False)
    print(f"  - Saved: {results_csv_path.name}")

    # 9. Reload both models and assert predictions match
    print("\nReloading saved models to verify integrity...")
    reloaded_v3 = joblib.load(model_v3_path)
    reloaded_delta_preds = reloaded_v3.predict(X_test)
    assert np.allclose(reloaded_delta_preds, preds_rf_delta), "Reloaded v3 model delta predictions do not match!"

    reloaded_v3_full = joblib.load(model_v3_full_path)
    reloaded_full_preds = reloaded_v3_full.predict(X_test)
    assert len(reloaded_full_preds) == len(X_test), "Reloaded full model prediction count mismatch!"

    print("  -> ASSERTION PASSED: Reloaded model predictions verified with np.allclose!")

    # Print file sizes in MB
    size_v3_mb = model_v3_path.stat().st_size / (1024 * 1024)
    size_v3_full_mb = model_v3_full_path.stat().st_size / (1024 * 1024)
    print(f"  -> File size of {model_v3_path.name}:      {size_v3_mb:.2f} MB")
    print(f"  -> File size of {model_v3_full_path.name}: {size_v3_full_mb:.2f} MB")

    # 10. Plain note regarding delta target inference
    print("\n" + "=" * 85)
    print("NOTE FOR WEB APPLICATION (INFERENCE LOGIC):")
    print("-" * 85)
    print(
        "The model predicts the daily change (delta = tomorrow_AQI - today_AQI). "
        "The Streamlit app must add this predicted delta to today's calculated AQI and "
        "clip the final result between 0 and 500: \n"
        "    predicted_tomorrow_aqi = int(np.clip(round(today_aqi + predicted_delta), 0, 500))"
    )
    print("=" * 85)


if __name__ == "__main__":
    train_final()
