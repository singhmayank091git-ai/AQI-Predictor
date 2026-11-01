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



## Day 1 and Step 6 (Steps 1-6, done earlier)
- Steps 1-3: Delhi data loaded and cleaned (2,009 daily rows, 2015-01-01 to 2020-07-01). Dropped Xylene (39% missing) and unused columns. Features in src/features.py (12 features, target = tomorrow's AQI). Leak check passed.
- Step 4: Time split. Train 1,344 rows (2015-01-07 to 2018-12-31), test 547 rows (2019-01-01 to 2020-06-30). Full test period results: Baseline MAE 35.51, category accuracy 66.7%. Linear Regression MAE 34.08. Random Forest MAE 29.78, RMSE 41.11, R2 0.863, category accuracy 74.2%. Random Forest beat the baseline on all slices. Weak at sudden spikes. Top features: aqi_today, pm25, pm10.
- Step 5: Saved models/delhi_aqi_model.joblib (trained on 2015-2018, for Demo Mode) and models/delhi_aqi_model_full.joblib (trained on all data). Test rows in data/processed/delhi_test.csv. Library versions pinned in requirements.txt.
- Step 6: src/data_fetch.py fetches the last 7 days of Delhi pollutants from Open-Meteo and returns daily means. CO converted to mg/m3. Live PM10 matches historical October medians; O3, SO2 and CO differ a lot (modelled data), so the live AQI uses only PM2.5, PM10 and NO2.
- Severe category is 401 and above. Training AQI goes up to 716; the calculator caps at 500 and shows 500+.
- Decision: the original Kaggle AQI is on a different scale from our calculator (about 23 points higher). Step 8 retrains the model on AQI calculated by our own calculator, so training and the live app use the same definition.