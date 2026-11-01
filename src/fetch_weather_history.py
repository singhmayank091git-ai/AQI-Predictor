"""
Historical Weather Fetcher Module (Step 8c).

Downloads historical hourly weather data for Delhi from Open-Meteo Historical
Weather API (2015-01-01 to 2020-07-01), aggregates them into daily metrics,
validates chronological continuity against delhi_clean.csv, and saves to
data/processed/delhi_weather_daily.csv.
"""

import sys
import time
from pathlib import Path
import requests
import pandas as pd

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def fetch_hourly_weather(
    lat: float = 28.6139,
    lon: float = 77.2090,
    start_date: str = "2015-01-01",
    end_date: str = "2020-07-01",
    timeout: int = 60,
) -> pd.DataFrame:
    """
    Fetch historical hourly weather data from Open-Meteo Archive API.
    Tries a single request first; if rejected or timed out, splits by year.

    Parameters:
    -----------
    lat : float
        Latitude for Delhi.
    lon : float
        Longitude for Delhi.
    start_date : str
        Start date in 'YYYY-MM-DD' format.
    end_date : str
        End date in 'YYYY-MM-DD' format.
    timeout : int
        Request timeout in seconds.

    Returns:
    --------
    pd.DataFrame
        DataFrame of hourly readings with DatetimeIndex and weather variables.
    """
    base_url = "https://archive-api.open-meteo.com/v1/archive"
    variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "precipitation",
        "surface_pressure",
    ]
    hourly_param = ",".join(variables)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_param,
        "timezone": "Asia/Kolkata",
    }

    print(f"Requesting historical weather from Open-Meteo ({start_date} to {end_date})...")

    # 1. Primary Attempt: Single Request for the whole period
    try:
        response = requests.get(base_url, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        if "hourly" in data:
            print("  -> Single request succeeded!")
            df_hourly = pd.DataFrame(data["hourly"])
            return df_hourly
        else:
            print("  -> Warning: 'hourly' field missing in API response. Falling back to yearly requests.")
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"  -> Single request failed ({e}). Splitting request by year...")

    # 2. Fallback: Split by Year (2015, 2016, 2017, 2018, 2019, 2020)
    year_chunks = [
        ("2015-01-01", "2015-12-31"),
        ("2016-01-01", "2016-12-31"),
        ("2017-01-01", "2017-12-31"),
        ("2018-01-01", "2018-12-31"),
        ("2019-01-01", "2019-12-31"),
        ("2020-01-01", end_date),
    ]

    all_chunks = []
    for chunk_start, chunk_end in year_chunks:
        print(f"  Fetching chunk {chunk_start} to {chunk_end}...")
        chunk_params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start,
            "end_date": chunk_end,
            "hourly": hourly_param,
            "timezone": "Asia/Kolkata",
        }
        try:
            chunk_resp = requests.get(base_url, params=chunk_params, timeout=timeout)
            chunk_resp.raise_for_status()
            chunk_data = chunk_resp.json()
            if "hourly" not in chunk_data:
                raise ValueError(f"Missing 'hourly' data for chunk {chunk_start} to {chunk_end}")
            all_chunks.append(pd.DataFrame(chunk_data["hourly"]))
            time.sleep(0.5)  # Friendly rate-limiting pause
        except Exception as chunk_err:
            raise RuntimeError(
                f"Failed to fetch chunk {chunk_start} to {chunk_end}: {chunk_err}"
            ) from chunk_err

    combined_hourly = pd.concat(all_chunks, ignore_index=True)
    return combined_hourly


def process_to_daily(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate hourly weather observations into daily summary metrics.

    Parameters:
    -----------
    hourly_df : pd.DataFrame
        Hourly weather observations.

    Returns:
    --------
    pd.DataFrame
        Daily DataFrame with Date index and aggregated columns:
        - temp_mean: mean temperature (°C)
        - humidity_mean: mean relative humidity (%)
        - wind_mean: mean wind speed (km/h)
        - rain_sum: total daily precipitation (mm)
        - pressure_mean: mean surface pressure (hPa)
    """
    hourly_df["time"] = pd.to_datetime(hourly_df["time"])
    hourly_df["Date"] = hourly_df["time"].dt.strftime("%Y-%m-%d")

    daily_df = hourly_df.groupby("Date").agg(
        temp_mean=("temperature_2m", "mean"),
        humidity_mean=("relative_humidity_2m", "mean"),
        wind_mean=("wind_speed_10m", "mean"),
        rain_sum=("precipitation", "sum"),
        pressure_mean=("surface_pressure", "mean"),
    )

    # Clean index
    daily_df.index = pd.DatetimeIndex(daily_df.index, name="Date")

    # Round metrics to 2 decimal places for clean persistence
    daily_df = daily_df.round(2)
    return daily_df


def main():
    """
    Execute weather download, aggregation, validation, and export.
    """
    print("=" * 75)
    print("STEP 8c: HISTORICAL WEATHER DOWNLOAD (DELHI, 2015-01-01 to 2020-07-01)")
    print("=" * 75)

    clean_path = ROOT_DIR / "data" / "processed" / "delhi_clean.csv"
    output_path = ROOT_DIR / "data" / "processed" / "delhi_weather_daily.csv"

    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned pollution dataset not found at {clean_path}")

    # 1. Fetch hourly weather from Open-Meteo
    hourly_data = fetch_hourly_weather()
    print(f"Total hourly observations downloaded: {len(hourly_data)}")

    # 2. Aggregate to daily
    daily_weather = process_to_daily(hourly_data)

    # 3. Print verification statistics
    print("\n" + "=" * 75)
    print("WEATHER DATASET SUMMARY STATISTICS")
    print("=" * 75)
    print(f"Date Range:              {daily_weather.index.min().strftime('%Y-%m-%d')} to {daily_weather.index.max().strftime('%Y-%m-%d')}")
    print(f"Total Daily Rows:        {len(daily_weather)}")
    print("\nMissing Values per Column:")
    print(daily_weather.isna().sum().to_string())

    print("\nDescriptive Statistics (df.describe()):")
    print("-" * 75)
    print(daily_weather.describe().to_string())
    print("-" * 75)

    # 4. Check date alignment with delhi_clean.csv
    clean_df = pd.read_csv(clean_path, parse_dates=["Date"])
    clean_dates = set(clean_df["Date"].dt.strftime("%Y-%m-%d"))
    weather_dates = set(daily_weather.index.strftime("%Y-%m-%d"))

    diff_in_clean_not_weather = clean_dates - weather_dates
    diff_in_weather_not_clean = weather_dates - clean_dates

    print("\nDATE ALIGNMENT VERIFICATION:")
    print(f"  delhi_clean.csv days:     {len(clean_dates)}")
    print(f"  delhi_weather_daily days: {len(weather_dates)}")

    if not diff_in_clean_not_weather and not diff_in_weather_not_clean:
        print("  -> SUCCESS: All 2,009 dates match delhi_clean.csv exactly (0 mismatches)!")
    else:
        if diff_in_clean_not_weather:
            print(f"  -> Dates in clean but NOT in weather: {sorted(list(diff_in_clean_not_weather))}")
        if diff_in_weather_not_clean:
            print(f"  -> Dates in weather but NOT in clean: {sorted(list(diff_in_weather_not_clean))}")

    # 5. Save to data/processed/delhi_weather_daily.csv
    daily_weather.to_csv(output_path, index=True)
    print(f"\nSaved daily weather to: {output_path.name} ({len(daily_weather)} rows)")
    print("=" * 75)


if __name__ == "__main__":
    main()
