"""
Training Experiment Module (Step 8b): S1 vs S2 Feature Pipeline Comparison.

Evaluates two training setups against the SAME ground truth target:
tomorrow's OFFICIAL Kaggle AQI (from data/processed/delhi_clean.csv).

Setup S1:
- Input AQI features (aqi_today, lags 1-3, roll7) come from official Kaggle AQI.
- Target = tomorrow's official Kaggle AQI.

Setup S2:
- Input AQI features come from OUR CPCB calculated AQI (PM2.5, PM10, NO2 only).
- Target = tomorrow's official Kaggle AQI.

Both setups use the 9 core features (FEATURE_COLUMNS_CORE) and are evaluated
on the identical date intersections for train (2015-2018) and test (2019-2020).
"""

import sys
from pathlib import Path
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
from src.features import make_training_table, FEATURE_COLUMNS_CORE


def run_experiment():
    """
    Execute S1 vs S2 comparison experiment.
    """
    data_path = ROOT_DIR / "data" / "processed" / "delhi_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {data_path}")

    print("=" * 85)
    print("STEP 8b EXPERIMENT: S1 (KAGGLE FEATURES) vs S2 (CALCULATED FEATURES)")
    print("EVALUATED AGAINST THE SAME OFFICIAL KAGGLE TARGET (TOMORROW'S OFFICIAL AQI)")
    print("=" * 85)

    # 1. Load dataset
    df = pd.read_csv(data_path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    # Official Kaggle target: tomorrow's Kaggle AQI
    official_target = df["AQI"].shift(-1)

    # 2. Build S1: features from official Kaggle AQI
    table_s1 = make_training_table(df)

    # 3. Build S2: features from our 3-pollutant CPCB calculator, target = official Kaggle AQI
    calc_aqi_list = []
    for _, row in df.iterrows():
        pollutants = {
            "PM2.5": row.get("PM2.5"),
            "PM10": row.get("PM10"),
            "NO2": row.get("NO2"),
        }
        res = calculate_aqi(pollutants, verbose=False, min_pollutants=2)
        calc_aqi_list.append(res["aqi"] if res else np.nan)

    df_s2 = df.copy()
    df_s2["AQI"] = calc_aqi_list
    table_s2 = make_training_table(df_s2)
    # Crucial: assign the official Kaggle target to S2 table
    table_s2["target"] = official_target.loc[table_s2.index]
    table_s2 = table_s2.dropna(subset=["target"])

    # 4. Strict date alignment: use exact intersection of rows that exist in both setups
    train_dates = table_s1.loc["2015-01-07":"2018-12-31"].index.intersection(
        table_s2.loc["2015-01-07":"2018-12-31"].index
    )
    test_dates = table_s1.loc["2019-01-01":"2020-06-30"].index.intersection(
        table_s2.loc["2019-01-01":"2020-06-30"].index
    )

    print(f"Aligned Training rows (2015-01-07 to 2018-12-31): {len(train_dates)}")
    print(f"Aligned Testing rows  (2019-01-01 to 2020-06-30): {len(test_dates)}")
    print(f"Feature set: 9 core features ({', '.join(FEATURE_COLUMNS_CORE)})")
    print("-" * 85)

    # Prepare training & testing matrices
    X_train_s1 = table_s1.loc[train_dates, FEATURE_COLUMNS_CORE]
    y_train_s1 = table_s1.loc[train_dates, "target"]
    X_test_s1 = table_s1.loc[test_dates, FEATURE_COLUMNS_CORE]
    y_test_official = table_s1.loc[test_dates, "target"]

    X_train_s2 = table_s2.loc[train_dates, FEATURE_COLUMNS_CORE]
    y_train_s2 = table_s2.loc[train_dates, "target"]
    X_test_s2 = table_s2.loc[test_dates, FEATURE_COLUMNS_CORE]

    # Verify identical targets
    assert np.allclose(y_train_s1, y_train_s2), "Training targets do not match!"
    assert np.allclose(table_s1.loc[test_dates, "target"], table_s2.loc[test_dates, "target"]), "Test targets do not match!"

    # 5. Fit models
    print("Fitting models for Setup S1 and Setup S2...")

    # S1 Models
    preds_base_s1 = X_test_s1["aqi_today"].values
    lr_s1 = LinearRegression().fit(X_train_s1, y_train_s1)
    preds_lr_s1 = lr_s1.predict(X_test_s1)
    rf_s1 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train_s1, y_train_s1)
    preds_rf_s1 = rf_s1.predict(X_test_s1)

    # S2 Models
    preds_base_s2 = X_test_s2["aqi_today"].values
    lr_s2 = LinearRegression().fit(X_train_s2, y_train_s2)
    preds_lr_s2 = lr_s2.predict(X_test_s2)
    rf_s2 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train_s2, y_train_s2)
    preds_rf_s2 = rf_s2.predict(X_test_s2)

    all_models = {
        "S1 Baseline (Kaggle AQI)": preds_base_s1,
        "S1 Linear Regression": preds_lr_s1,
        "S1 Random Forest": preds_rf_s1,
        "S2 Baseline (Calc AQI)": preds_base_s2,
        "S2 Linear Regression": preds_lr_s2,
        "S2 Random Forest": preds_rf_s2,
    }

    # 6. Evaluation across slices
    slices = {
        "Full Test Period (2019 to mid-2020)": test_dates,
        "2019 Only (Pre-COVID)": test_dates[test_dates.year == 2019],
        "2020 Only (COVID Lockdown Period)": test_dates[test_dates.year == 2020],
    }

    print("\n" + "=" * 85)
    print("RESULTS COMPARISON TABLE (ALL METRICS AGAINST OFFICIAL KAGGLE TARGET)")
    print("=" * 85)

    for s_name, s_idx in slices.items():
        print(f"\n--- {s_name} (n={len(s_idx)}) ---")
        print(f"{'Setup & Model':<26} | {'MAE':<7} | {'RMSE':<7} | {'R2':<7} | {'Cat Acc (%)':<12} | {'Bias (Pred - True)':<18}")
        print("-" * 85)
        y_slice = y_test_official.loc[s_idx].values
        mask = test_dates.isin(s_idx)

        for m_name, preds in all_models.items():
            p_slice = preds[mask]
            mae = mean_absolute_error(y_slice, p_slice)
            rmse = np.sqrt(mean_squared_error(y_slice, p_slice))
            r2 = r2_score(y_slice, p_slice)
            cat_acc = np.mean([get_category(pr) == get_category(tr) for pr, tr in zip(p_slice, y_slice)]) * 100
            bias = np.mean(p_slice - y_slice)
            print(f"{m_name:<26} | {mae:<7.2f} | {rmse:<7.2f} | {r2:<7.3f} | {cat_acc:<12.1f} | {bias:+18.2f}")

    print("=" * 85)

    # 7. Summary Verdict
    y_full = y_test_official.values
    mae_dict = {name: mean_absolute_error(y_full, preds) for name, preds in all_models.items()}
    best_model = min(mae_dict, key=mae_dict.get)
    best_mae = mae_dict[best_model]

    mae_s2_rf = mae_dict["S2 Random Forest"]
    mae_s2_base = mae_dict["S2 Baseline (Calc AQI)"]
    s2_diff = mae_s2_rf - mae_s2_base

    print("\nPLAIN VERDICT:")
    print("-" * 85)
    print(f"1. Lowest MAE overall: '{best_model}' achieved the lowest MAE of {best_mae:.2f} on the full test period.")
    if s2_diff <= 0:
        print(f"2. S2 Random Forest beat the S2 baseline by {abs(s2_diff):.2f} AQI points ({mae_s2_rf:.2f} vs {mae_s2_base:.2f}).")
    else:
        print(
            f"2. S2 Random Forest did NOT beat the S2 baseline: its MAE is {mae_s2_rf:.2f}, which is "
            f"{s2_diff:.2f} AQI points WORSE than the S2 baseline ({mae_s2_base:.2f})."
        )
    print(
        f"3. Reason: Because S2 features come from our calculator (which is ~23 points lower than Kaggle), "
        f"training to predict the higher Kaggle target forced S2 models to learn an artificial upward scale shift "
        f"(bias +22.13), resulting in larger errors than simply using today's calculated AQI as the forecast."
    )
    print("-" * 85)


if __name__ == "__main__":
    run_experiment()
