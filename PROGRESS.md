# Project Progress: AQI Predictor (Delhi)

## Completed Steps

### Step 7: CPCB AQI Calculator & Breakpoint Modules (Completed)
- **`src/breakpoints.py`**:
  - Implemented the official Central Pollution Control Board (CPCB 2014) National AQI breakpoint table.
  - Specified units: PM10, PM2.5, NO2, SO2, O3 in $\mu\text{g/m}^3$; CO in $\text{mg/m}^3$.
  - Structured continuous intervals with continuous boundary convention ($B_{lo}$ is previous band's upper limit; $I_{lo}$ is previous band's AQI upper limit).
  - Explicitly marked Severe band extrapolation assumption (linear extrapolation from previous band's slope, capped at 500).
- **`src/aqi_calc.py`**:
  - `sub_index(pollutant, value)`: Calculates individual pollutant sub-index using CPCB linear interpolation; handles missing/NaN values by returning `None`.
  - `calculate_aqi(values)`: Computes overall AQI as the maximum sub-index across available pollutants, determines dominant pollutant, and verifies CPCB rule (minimum 3 pollutants, at least one being PM2.5 or PM10). Integrates category lookup from `src/advice.py`.
  - Verification test assertions passed for CPCB worked examples (PM2.5=150 $\to$ 323, PM2.5=45 $\to$ 75) and band edges (30 $\to$ 50, 60 $\to$ 100, 90 $\to$ 200, 120 $\to$ 300, 250 $\to$ 400).
- **`src/validate_aqi.py`**:
  - Validated CPCB AQI calculation against 1,960 days ($AQI \le 500$) from Kaggle historical Delhi dataset (`data/processed/delhi_clean.csv`).
  - Compared all 6 pollutants vs 3 core pollutants (PM2.5, PM10, NO2).
- **`src/validate_live.py`**:
  - Tested live comparison of the last 8 days from Open-Meteo API using `fetch_daily_pollutants()`.

### Step 7b: AQI Calculator vs Model Training AQI Gap Diagnosis (Completed)
- **`src/diagnose_aqi_gap.py`**:
  - Evaluated bias and correlation between the 3-pollutant CPCB calculator and Kaggle AQI over 1,950 historical days (Pearson correlation = 0.9205, overall bias = -22.89 points).
  - Identified top 5 positive difference days (driven by high PM10 dust storms) and top 5 negative difference days (driven by non-particulate factors like high CO or capped at 500).
  - Executed the key test with `models/delhi_aqi_model.joblib` across test period (2019-01-01 to 2020-06-30):
    - Setup A (Original Kaggle AQI features): MAE = 29.78, RMSE = 41.11, Category Accuracy = 74.2%
    - Setup B (Calculated AQI features): MAE = 28.94, RMSE = 40.14, Category Accuracy = 74.6%
  - Verdict: Feeding calculated AQI into the model does not degrade performance; MAE slightly improves by 0.84 points and category accuracy improves by 0.4%.

### Step 8: Retraining on Consistent CPCB AQI Definition (Completed)
- **`src/aqi_calc.py`**:
  - Added optional `min_pollutants=3` parameter to `calculate_aqi`. Keeps CPCB standard 3-pollutant minimum for live inference, while allowing `min_pollutants=2` as fallback during historical training so days with missing PM10 are retained.
- **`src/features.py`**:
  - Added `FEATURE_COLUMNS_CORE` containing 9 core features (`aqi_today`, `aqi_lag1`, `aqi_lag2`, `aqi_lag3`, `aqi_roll7`, `pm25`, `pm10`, `no2`, `month`) without modifying existing functions or 12-feature list.
- **`src/train_model.py`**:
  - Replaced target and AQI features with 3-pollutant CPCB calculated AQI across all days in `delhi_clean.csv` (0 missing days).
  - Built training table (1,892 rows, 2015-01-07 to 2020-06-30). Time split: Train = 1,345 rows (2015-2018), Test = 547 rows (2019-2020).
  - Evaluated Baseline, Linear Regression, and Random Forest across 12-feature and 9-core-feature configurations across 3 slices.
  - Honest findings:
    - Random Forest (9 core) did NOT beat the baseline on MAE on the full test period (MAE 44.14 vs Baseline 42.64, higher by 1.50 points).
    - Omitting SO2, CO, and O3 caused virtually no performance change (+0.28 MAE points: 43.86 vs 44.14).
    - Linear Regression (9 core) achieved the best overall MAE of 41.56, beating the baseline by 1.08 points.
  - Saved artifacts:
    - `models/delhi_aqi_model_v2.joblib` (9 core features, trained on 2015-2018 for Demo Mode)
    - `models/delhi_aqi_model_v2_full.joblib` (9 core features, trained on all rows for live app)
    - `models/feature_columns_v2.json`
    - `data/processed/delhi_test_v2.csv` (547 test rows)
    - `data/processed/model_results_v2.csv`
  - Reloaded and verified exact model predictions with `np.allclose`.

### Step 8b: S1 vs S2 Training Setup Experiment (Completed)
- **`src/train_experiment.py`**:
  - Compared Setup S1 (Kaggle AQI features) vs Setup S2 (Calculated AQI features), both using 9 core features and evaluated against the identical target: tomorrow's OFFICIAL Kaggle AQI on aligned dates (Train: 1,344 rows, Test: 547 rows).
  - Evaluated Baseline, Linear Regression, and Random Forest across Full Test, 2019, and 2020 slices.
  - Verdict:
    - Lowest MAE overall: S1 Random Forest achieved the lowest MAE of 30.25 (RMSE 42.01, R2 0.857, Cat Acc 73.7%).
    - S2 Random Forest (MAE 35.92) did NOT beat the S2 Baseline (MAE 31.69).
    - Reason: Scale mismatch between features (~23 points lower than Kaggle) and target (Kaggle AQI) forced the model to attempt an upward scale correction (+22.13 bias), degrading predictions compared to using today's calculated AQI directly.

### Step 8c: Historical Weather Download & Processing (Completed)
- **`src/fetch_weather_history.py`**:
  - Downloaded 48,216 hourly weather observations for Delhi (lat 28.6139, lon 77.2090) from Open-Meteo Historical Weather API (2015-01-01 to 2020-07-01).
  - Converted to daily values: `temp_mean` (°C), `humidity_mean` (%), `wind_mean` (km/h), `rain_sum` (mm), `pressure_mean` (hPa).
  - Validated dataset: exactly 2,009 rows matching the date index of `data/processed/delhi_clean.csv` (0 mismatches, 0 missing values).
  - Saved to `data/processed/delhi_weather_daily.csv`.

### Step 8d: Weather Features & Delta Target Experiment (Completed)
- **`src/train_weather_experiment.py`**:
  - Investigated weather features across 3 sets (F0=9 core, F1=14 with today's weather, F2=19 with tomorrow's weather) and 2 target formulations (T_level and T_delta).
  - Evaluated 13 model configurations across Full Test, 2019, and 2020 slices.
  - Findings:
    - Best overall MAE: Linear Regression with F2 achieved 37.82, beating baseline (42.64) by 4.81 points.
    - Weather helped Random Forest under T_delta formulation significantly: MAE dropped from 44.47 (F0) to 38.37 (F2), beating the baseline by 4.26 points.
    - Tomorrow's weather helped much more than today's: `wind_next` (13.1%) and `rain_next` (6.5%) were the top environmental drivers of AQI change.
    - Caveat noted: Test used recorded historical weather; real-world live forecast performance will be slightly lower due to forecast uncertainty.






## Day 1 and Step 6 (Steps 1-6, done earlier)
- Steps 1-3: Delhi data loaded and cleaned (2,009 daily rows, 2015-01-01 to 2020-07-01). Dropped Xylene (39% missing) and unused columns. Features in src/features.py (12 features, target = tomorrow's AQI). Leak check passed.
- Step 4: Time split. Train 1,344 rows (2015-01-07 to 2018-12-31), test 547 rows (2019-01-01 to 2020-06-30). Full test period results: Baseline MAE 35.51, category accuracy 66.7%. Linear Regression MAE 34.08. Random Forest MAE 29.78, RMSE 41.11, R2 0.863, category accuracy 74.2%. Random Forest beat the baseline on all slices. Weak at sudden spikes. Top features: aqi_today, pm25, pm10.
- Step 5: Saved models/delhi_aqi_model.joblib (trained on 2015-2018, for Demo Mode) and models/delhi_aqi_model_full.joblib (trained on all data). Test rows in data/processed/delhi_test.csv. Library versions pinned in requirements.txt.
- Step 6: src/data_fetch.py fetches the last 7 days of Delhi pollutants from Open-Meteo and returns daily means. CO converted to mg/m3. Live PM10 matches historical October medians; O3, SO2 and CO differ a lot (modelled data), so the live AQI uses only PM2.5, PM10 and NO2.
- Severe category is 401 and above. Training AQI goes up to 716; the calculator caps at 500 and shows 500+.
- Decision: the original Kaggle AQI is on a different scale from our calculator (about 23 points higher). Step 8 retrains the model on AQI calculated by our own calculator, so training and the live app use the same definition.