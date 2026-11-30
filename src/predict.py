"""
Live Prediction Module.

Loads the final production model (v3) and produces tomorrow's AQI forecast
for Delhi using today's live pollutant data and weather forecasts.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path so sibling src/ modules can be imported directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib

from src.data_fetch import fetch_daily_pollutants, fetch_daily_weather, DataFetchError
from src.data_fetch_openaq import fetch_daily_pollutants_openaq
from src.aqi_calc import calculate_aqi, sub_index
from src.advice import get_category
from src.features import build_features_v3, FEATURE_COLUMNS_V3

# Module-level cache: the model file is only read from disk once per process.
# In Streamlit, replace this pattern with @st.cache_resource on a wrapper.
_MODEL_V3_FULL = None


def _load_model():
    """Load delhi_aqi_model_v3_full.joblib once; return cached copy thereafter."""
    global _MODEL_V3_FULL
    if _MODEL_V3_FULL is None:
        model_path = ROOT_DIR / "models" / "delhi_aqi_model_v3_full.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {model_path}. "
                "Run src/train_final.py first to generate it."
            )
        _MODEL_V3_FULL = joblib.load(model_path)
    return _MODEL_V3_FULL


def _check_feature_columns():
    """
    Assert that FEATURE_COLUMNS_V3 in memory matches the saved JSON exactly.
    A column order mismatch would silently produce wrong predictions.
    """
    cols_path = ROOT_DIR / "models" / "feature_columns_v3.json"
    if not cols_path.exists():
        raise FileNotFoundError(
            f"Feature columns JSON not found at {cols_path}. "
            "Run src/train_final.py first."
        )
    with open(cols_path) as f:
        saved_cols = json.load(f)
    if saved_cols != FEATURE_COLUMNS_V3:
        raise ValueError(
            "FEATURE_COLUMNS_V3 in src/features.py does NOT match "
            "models/feature_columns_v3.json.\n"
            f"  In code : {FEATURE_COLUMNS_V3}\n"
            f"  In JSON  : {saved_cols}"
        )


OPENAQ_SOURCE = "OpenAQ (CPCB stations)"
OPENMETEO_FALLBACK_SOURCE = "Open-Meteo (modelled, may underestimate severe pollution)"


def fetch_live_inputs() -> tuple:
    """
    Fetch live pollutant data (OpenAQ primary, Open-Meteo fallback) and weather forecast.

    Returns
    -------
    tuple: (pollutant_df, pollutant_meta, weather_df, weather_meta, source)
    """
    try:
        pollutant_df, pollutant_meta = fetch_daily_pollutants_openaq(past_days=7)
        usable_days = int(
            pollutant_df[["PM2.5", "PM10", "NO2"]].notna().all(axis=1).sum()
        )
        if usable_days < 5:
            raise DataFetchError(
                f"OpenAQ returned only {usable_days} usable days (minimum 5 required)."
            )
        source = OPENAQ_SOURCE
    except DataFetchError:
        pollutant_df, pollutant_meta = fetch_daily_pollutants(past_days=7)
        source = OPENMETEO_FALLBACK_SOURCE

    weather_df = fetch_daily_weather(past_days=7, forecast_days=2)
    weather_meta = {
        "source": "Open-Meteo (forecast)",
        "total_days_fetched": len(weather_df),
    }
    return pollutant_df, pollutant_meta, weather_df, weather_meta, source


def predict_tomorrow(live_inputs: tuple = None) -> dict:
    """
    Fetch live data (or use provided live_inputs), build v3 features, and return
    tomorrow's AQI forecast.

    HOW IT WORKS (plain-English summary for the viva):
    1. Download the last 7 days of Delhi pollutant readings (OpenAQ CPCB stations
       with Open-Meteo fallback) and a 2-day weather forecast from Open-Meteo.
    2. For each day, calculate AQI from PM2.5, PM10 and NO2 using the CPCB
       breakpoint formula -- the same formula used during training.
    3. Build the 19 model features: 5 AQI lags/stats, PM2.5/PM10/NO2, month,
       today's weather, and tomorrow's weather forecast.
    4. The model predicts the CHANGE in AQI (delta). Add that to today's AQI
       and clip to [0, 500] to get tomorrow's forecast.

    Returns
    -------
    dict with keys:
        today_date          str          "YYYY-MM-DD"
        today_aqi           int          calculated CPCB AQI for today
        today_category      str          e.g. "Moderate"
        dominant_pollutant  str          pollutant driving today's AQI
        predicted_aqi       int          tomorrow's forecast AQI
        predicted_category  str          tomorrow's forecast category
        predicted_delta     float        raw delta predicted by the model
        history             pd.DataFrame last 7 days: date, aqi, category
        weather_today       dict         today's aggregated weather values
        weather_tomorrow    dict         tomorrow's weather forecast values
        is_partial_day      bool         True if today's data is incomplete
        hours_elapsed_today int          hours of today's data fetched so far
        source              str          pollution data source label
        today_station_count int or None  OpenAQ stations used today (None for fallback)
    """
    # Step 1 -- Fetch live pollutant and weather data (or unpack cached inputs)
    if live_inputs is None:
        live_inputs = fetch_live_inputs()
    pollutant_df, meta, weather_df, _weather_meta, source = live_inputs
    poll_df = pollutant_df.copy()

    # Step 2 -- Calculate CPCB AQI per day (PM2.5, PM10, NO2 only)
    aqi_series = {}
    dominant_series = {}
    for date, row in poll_df.iterrows():
        pollutants = {
            "PM2.5": row.get("PM2.5"),
            "PM10":  row.get("PM10"),
            "NO2":   row.get("NO2"),
        }
        # min_pollutants=3 (default): all three must be present for a live day
        result = calculate_aqi(pollutants, verbose=False, min_pollutants=3)
        if result is not None:
            aqi_series[date]      = result["aqi"]
            dominant_series[date] = result["dominant_pollutant"]
        else:
            aqi_series[date]      = float("nan")
            dominant_series[date] = None

    poll_df["AQI"]                = pd.Series(aqi_series)
    poll_df["dominant_pollutant"] = pd.Series(dominant_series)

        # Fill short gaps in daily AQI, the same way the training data was cleaned
    # (time interpolation, at most 2 days). Only gaps BETWEEN valid days are filled,
    # so today is never filled from an earlier day.
    poll_df["AQI"] = poll_df["AQI"].astype(float).interpolate(
        method="time", limit=2, limit_area="inside"
    )
    still_missing = poll_df.index[poll_df["AQI"].isna()].tolist()
    if still_missing:
        raise ValueError(
            "Not enough recent data to build the forecast. Days with no valid AQI: "
            + ", ".join(str(d.date()) for d in still_missing)
        )

    # Step 3 -- Identify today
    today_date_str = meta["today_date"]
    today_ts       = pd.Timestamp(today_date_str)

    if today_ts not in poll_df.index:
        raise ValueError(
            f"Today ({today_date_str}) was not found in the fetched pollutant data. "
            "The API may not have returned data for today yet."
        )

    # Step 4 -- Build v3 features and take today's row
    _check_feature_columns()
    features_v3 = build_features_v3(poll_df, weather_df)

    if today_ts not in features_v3.index:
        raise ValueError(
            f"Today ({today_date_str}) is missing from the feature table. "
            "Need at least 7 past days of history for the rolling features."
        )

    today_row = features_v3.loc[[today_ts], FEATURE_COLUMNS_V3]  # shape (1, 19)

    nan_cols = today_row.columns[today_row.isna().any()].tolist()
    if nan_cols:
        raise ValueError(
            f"Today's feature row has NaN in: {nan_cols}. "
            "The API may not yet have tomorrow's weather forecast, or a "
            "pollutant reading is missing."
        )

    # Step 5 -- Predict
    model         = _load_model()
    today_aqi_raw = poll_df.loc[today_ts, "AQI"]
    today_aqi     = int(round(today_aqi_raw))
    dominant      = poll_df.loc[today_ts, "dominant_pollutant"] or "Unknown"

        # Today's raw pollutant values and their CPCB sub-indices (for the breakdown panel)
    today_pollutants = {
        p: round(float(poll_df.loc[today_ts, p]), 1) for p in ["PM2.5", "PM10", "NO2"]
    }
    today_sub_indices = {}
    for p, v in today_pollutants.items():
        s = sub_index(p, v)
        if s is not None:
            today_sub_indices[p] = int(round(s))

    predicted_delta = float(model.predict(today_row)[0])
    # Clipping formula: same as used in training evaluation and train_final.py
    predicted_aqi   = int(np.clip(round(today_aqi_raw + predicted_delta), 0, 500))

    # Step 6 -- History table (last 7 complete past days, not today)
    history_df = poll_df[["AQI"]].copy()
    history_df = history_df[history_df.index < today_ts].tail(7)
    history_df["category"] = history_df["AQI"].apply(
        lambda v: get_category(int(round(v))) if pd.notna(v) else "Unknown"
    )
    history_df.index.name = "date"
    history_df = history_df.rename(columns={"AQI": "aqi"})

    # Step 7 -- Extract weather dicts for today and tomorrow
    weather_cols = ["temp_mean", "humidity_mean", "wind_mean", "rain_sum", "pressure_mean"]
    tomorrow_ts  = today_ts + pd.Timedelta(days=1)

    def _weather_row(ts):
        """Return weather dict for a date, or empty dict if not available."""
        if ts in weather_df.index:
            r = weather_df.loc[ts, weather_cols]
            return {col: round(float(r[col]), 1) for col in weather_cols}
        return {}

    weather_today    = _weather_row(today_ts)
    weather_tomorrow = _weather_row(tomorrow_ts)

    today_station_count = (
        meta.get("n_stations_used_today") if source == OPENAQ_SOURCE else None
    )

    # Step 8 -- Return
    return {
        "today_date":          today_date_str,
        "today_aqi":           today_aqi,
        "today_category":      get_category(today_aqi),
        "dominant_pollutant":  dominant,
        "predicted_aqi":       predicted_aqi,
        "predicted_category":  get_category(predicted_aqi),
        "predicted_delta":     round(predicted_delta, 1),
        "history":             history_df,
        "weather_today":       weather_today,
        "weather_tomorrow":    weather_tomorrow,
        "is_partial_day":      meta["is_partial_day"],
        "hours_elapsed_today": meta["hours_elapsed_today"],
        "source":                   source,
        "today_station_count":      today_station_count,
        "today_pollutants":         today_pollutants,
        "today_sub_indices":        today_sub_indices,
        "data_latest_time_ist":     meta.get("latest_data_time_ist"),
        "data_age_hours":           meta.get("data_age_hours"),
        "station_latest_times":     meta.get("station_latest_times"),
        "station_age_median_hours": meta.get("station_age_median_hours"),
    }


if __name__ == "__main__":
    print("=" * 65)
    print("  LIVE AQI PREDICTION -- Delhi (CPCB v3 model)")
    print("=" * 65)

    try:
        result = predict_tomorrow()

        print(f"\nToday  : {result['today_date']}")
        if result["today_station_count"] is not None:
            print(f"Source : {result['source']}, {result['today_station_count']} stations")
        else:
            print(f"Source : {result['source']}")
        if result.get("data_latest_time_ist") and result.get("data_age_hours") is not None:
            print(
                f"Freshness : Data up to {result['data_latest_time_ist']} "
                f"({result['data_age_hours']} h ago; median station age {result['station_age_median_hours']} h)"
            )
        if result["is_partial_day"]:
            print(
                "Today's value includes forecast data for the remaining hours of the day."
            )

        print("\n-- TODAY " + "-" * 56)
        print(f"  AQI      : {result['today_aqi']}  ({result['today_category']})")
        print(f"  Dominant : {result['dominant_pollutant']}")
        if result["weather_today"]:
            w = result["weather_today"]
            print(
                f"  Weather  : {w['temp_mean']}C | Humidity {w['humidity_mean']}% | "
                f"Wind {w['wind_mean']} km/h | Rain {w['rain_sum']} mm"
            )

        print("\n-- TOMORROW'S FORECAST " + "-" * 41)
        sign = "+" if result["predicted_delta"] >= 0 else ""
        print(f"  Predicted AQI   : {result['predicted_aqi']}  ({result['predicted_category']})")
        print(f"  Predicted delta : {sign}{result['predicted_delta']} AQI points from today")
        if result["weather_tomorrow"]:
            w = result["weather_tomorrow"]
            print(
                f"  Forecast weather: {w['temp_mean']}C | Humidity {w['humidity_mean']}% | "
                f"Wind {w['wind_mean']} km/h | Rain {w['rain_sum']} mm"
            )

        print("\n-- LAST 7 DAYS AQI HISTORY " + "-" * 37)
        if result["history"].empty:
            print("  (no history available)")
        else:
            print(f"  {'Date':<12}  {'AQI':>5}  Category")
            print(f"  {'-'*12}  {'-'*5}  {'-'*14}")
            for date, row in result["history"].iterrows():
                aqi_val = int(round(row["aqi"])) if pd.notna(row["aqi"]) else "N/A"
                print(f"  {str(date.date()):<12}  {str(aqi_val):>5}  {row['category']}")

        print("\n" + "=" * 65)
        print("  All checks passed. Prediction complete.")
        print("=" * 65)

    except (DataFetchError, FileNotFoundError, ValueError) as e:
        print(f"\n[ERROR] {e}")
        print("\nCommon causes:")
        print("  1. No internet -- Open-Meteo API unreachable.")
        print("  2. Missing model file -- run 'python src/train_final.py' first.")
        print("  3. Not enough days of pollutant data returned by the API.")
