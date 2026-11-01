"""
Live Air Quality Data Fetcher Module.

Fetches recent hourly air quality observations and forecasts from the
Open-Meteo Air Quality API for Delhi and aggregates them into daily averages.
"""

from datetime import datetime, timezone, timedelta
import pandas as pd
import requests

try:
    from zoneinfo import ZoneInfo
    KOLKATA_TZ = ZoneInfo("Asia/Kolkata")
except ImportError:
    # Fallback for systems without zoneinfo (UTC+5:30)
    KOLKATA_TZ = timezone(timedelta(hours=5, minutes=30))


class DataFetchError(Exception):
    """Custom exception raised when live air quality data fetching fails."""
    pass


def fetch_daily_pollutants(
    lat: float = 28.6139,
    lon: float = 77.2090,
    past_days: int = 7
) -> tuple[pd.DataFrame, dict]:
    """
    Fetch recent pollutant concentrations for Delhi from Open-Meteo API
    and aggregate hourly records into daily averages.

    Parameters:
    -----------
    lat : float, default=28.6139
        Latitude for Delhi.
    lon : float, default=77.2090
        Longitude for Delhi.
    past_days : int, default=7
        Number of past historical days to retrieve.

    Returns:
    --------
    tuple[pd.DataFrame, dict]:
        - pd.DataFrame: Daily pollutant averages with DatetimeIndex named 'Date'
          and columns: ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3'].
        - dict: Metadata containing information about partial day hours and fetch status.
    """
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone",
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    }

    # 1. Safe API call wrapped in try/except with 10s timeout
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
        if "hourly" not in payload:
            raise DataFetchError("API response did not contain 'hourly' data field.")
    except requests.exceptions.Timeout as e:
        raise DataFetchError(f"Open-Meteo API request timed out after 10 seconds: {e}") from e
    except requests.exceptions.RequestException as e:
        raise DataFetchError(f"Failed to fetch data from Open-Meteo API: {e}") from e
    except ValueError as e:
        raise DataFetchError(f"Failed to parse Open-Meteo JSON response: {e}") from e

    # 2. Parse hourly readings into DataFrame
    hourly_dict = payload["hourly"]
    df_hourly = pd.DataFrame(hourly_dict)
    df_hourly["time"] = pd.to_datetime(df_hourly["time"])

    # 3. Unit Conversions and Column Renaming:
    # Open-Meteo reports all pollutants in ug/m3.
    # CPCB and training data use:
    # - PM2.5, PM10, NO2, SO2, O3: ug/m3
    # - CO: mg/m3 -> Convert by dividing by 1000 (1 mg/m3 = 1000 ug/m3)
    df_hourly["PM2.5"] = df_hourly["pm2_5"]                        # ug/m3
    df_hourly["PM10"] = df_hourly["pm10"]                          # ug/m3
    df_hourly["NO2"] = df_hourly["nitrogen_dioxide"]               # ug/m3
    df_hourly["SO2"] = df_hourly["sulphur_dioxide"]                # ug/m3
    df_hourly["CO"] = df_hourly["carbon_monoxide"] / 1000.0        # Converted: ug/m3 -> mg/m3
    df_hourly["O3"] = df_hourly["ozone"]                          # ug/m3

    # Extract calendar date for daily grouping
    df_hourly["Date"] = df_hourly["time"].dt.floor("D")

    # 4. Check partial day completion for today (Asia/Kolkata timezone)
    now_kolkata = datetime.now(KOLKATA_TZ)
    today_date = pd.Timestamp(now_kolkata.date())
    
    # Count how many hourly observations have elapsed today
    current_naive_time = pd.Timestamp(now_kolkata.replace(tzinfo=None))
    today_hours_elapsed = (
        (df_hourly["Date"] == today_date) & 
        (df_hourly["time"] <= current_naive_time)
    ).sum()

    # NOTE: Calculating simple daily means is an MVP simplification for feature building.
    # The official CPCB averaging rules (24-hour averages for PM2.5, PM10, NO2, SO2;
    # 8-hour maximums for CO and O3) will be handled in aqi_calc.py.
    pollutant_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    df_daily = df_hourly.groupby("Date")[pollutant_cols].mean()
    df_daily.index = pd.DatetimeIndex(df_daily.index, name="Date")

    metadata = {
        "today_date": str(today_date.date()),
        "hours_elapsed_today": int(today_hours_elapsed),
        "is_partial_day": bool(now_kolkata.hour < 23),
        "total_days_fetched": len(df_daily),
        "last_updated": now_kolkata.strftime("%Y-%m-%d %H:%M:%S")
    }

    return df_daily, metadata


def fetch_daily_weather(
    lat: float = 28.6139,
    lon: float = 77.2090,
    past_days: int = 7,
    forecast_days: int = 2,
) -> pd.DataFrame:
    """
    Fetch recent and forecast weather for Delhi from Open-Meteo Forecast API
    and aggregate hourly records into daily values.

    NOTE ON DATA SOURCE DIFFERENCE:
    The training weather data came from the Open-Meteo Historical Weather API
    (archive reanalysis — it re-processes actual weather station records after the
    fact). This live fetch uses the Open-Meteo Forecast API (a model running in
    real time). The two agree closely but small differences in temperature,
    humidity and wind are expected and normal.

    Parameters:
    -----------
    lat : float, default=28.6139
        Latitude for Delhi.
    lon : float, default=77.2090
        Longitude for Delhi.
    past_days : int, default=7
        Number of past days to include (so we have enough history for lag features).
    forecast_days : int, default=2
        Number of future days to include. Must be at least 2 so tomorrow's row
        is present for the WEATHER_NEXT_COLUMNS shift in build_features_v3.

    Returns:
    --------
    pd.DataFrame
        Daily weather with a DatetimeIndex named 'Date' and columns:
        ['temp_mean', 'humidity_mean', 'wind_mean', 'rain_sum', 'pressure_mean']
        These names exactly match the training weather columns in delhi_weather_daily.csv.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "wind_speed_10m,"
            "precipitation,"
            "surface_pressure"
        ),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "Asia/Kolkata",
    }

    # Safe API call with 10-second timeout
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
        if "hourly" not in payload:
            raise DataFetchError("Open-Meteo Forecast API response did not contain 'hourly' data field.")
    except requests.exceptions.Timeout as e:
        raise DataFetchError(f"Open-Meteo Forecast API request timed out after 10 seconds: {e}") from e
    except requests.exceptions.RequestException as e:
        raise DataFetchError(f"Failed to fetch weather from Open-Meteo Forecast API: {e}") from e
    except ValueError as e:
        raise DataFetchError(f"Failed to parse Open-Meteo Forecast API JSON response: {e}") from e

    # Parse hourly readings
    hourly = payload["hourly"]
    df_hourly = pd.DataFrame(hourly)
    df_hourly["time"] = pd.to_datetime(df_hourly["time"])
    df_hourly["Date"] = df_hourly["time"].dt.floor("D")

    # Aggregate to daily values using the same names as the training dataset:
    # temp_mean   : daily mean temperature (°C)
    # humidity_mean: daily mean relative humidity (%)
    # wind_mean   : daily mean wind speed (km/h) — Open-Meteo already returns km/h
    # rain_sum    : daily total precipitation (mm)
    # pressure_mean: daily mean surface pressure (hPa)
    df_daily = df_hourly.groupby("Date").agg(
        temp_mean=("temperature_2m", "mean"),
        humidity_mean=("relative_humidity_2m", "mean"),
        wind_mean=("wind_speed_10m", "mean"),
        rain_sum=("precipitation", "sum"),
        pressure_mean=("surface_pressure", "mean"),
    )
    df_daily.index = pd.DatetimeIndex(df_daily.index, name="Date")

    return df_daily
