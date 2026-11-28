"""
Live Air Quality Data Fetcher Module using OpenAQ v3 (CPCB Regulatory Stations).

Fetches recent hourly air quality observations from OpenAQ v3 for selected
Delhi monitoring stations (CPCB/DPCC) and aggregates them into daily averages
weighted by spatial cluster size.

Matches the signature and DataFrame shape of src/data_fetch.py:
  fetch_daily_pollutants_openaq(past_days=7) -> (df_daily, meta)
"""

import os
import sys
import time
import math
import json
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from typing import Optional, Union, Tuple, List, Dict
import tomllib
from zoneinfo import ZoneInfo

# Add project root to sys.path so sibling src/ modules can be imported directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests
import numpy as np
import pandas as pd

# Import DataFetchError from existing data_fetch module for interface compatibility
try:
    from src.data_fetch import DataFetchError
except ImportError:
    class DataFetchError(Exception):
        """Custom exception raised when live air quality data fetching fails."""
        pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_URL = "https://api.openaq.org/v3"
KOLKATA_TZ = ZoneInfo("Asia/Kolkata")
REQUEST_TIMEOUT_S = 15.0

# A station-pollutant series whose latest reading is older than this is not used for "today"
MAX_STALE_HOURS = 12.0

# Path to the 12 representative Delhi stations discovered in Step D2
STATIONS_FILE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "data", "delhi_stations.json")
)

# Outlier cutoffs in ug/m3
OUTLIER_CUTOFFS = {
    "PM2.5": 1500.0,
    "PM10":  3000.0,
    "NO2":   1000.0,
}

# Conversion factor for NO2 in ppb to ug/m3:
# ASSUMPTION: 1 ppb NO2 = 1.88 ug/m3 at standard atmospheric conditions
# (25 degrees C, 1 atm, molecular weight 46.01 g/mol, molar volume 24.45 L/mol).
NO2_PPB_TO_UGM3 = 1.88


# ---------------------------------------------------------------------------
# 1. Safe API Key Loader
# ---------------------------------------------------------------------------
def load_api_key() -> str:
    """
    Load the OpenAQ API key securely without ever printing or logging it.

    Priority:
      1. Environment variable: OPENAQ_API_KEY
      2. Streamlit secrets: st.secrets["OPENAQ_API_KEY"] (if streamlit is present)
      3. File: .streamlit/secrets.toml using tomllib
    """
    # 1. Environment variable
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if key:
        return key

    # 2. Streamlit secrets (if running inside a Streamlit context)
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "OPENAQ_API_KEY" in st.secrets:
            key = str(st.secrets["OPENAQ_API_KEY"]).strip()
            if key:
                return key
    except Exception:
        pass

    # 3. .streamlit/secrets.toml
    toml_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".streamlit", "secrets.toml")
    )
    if os.path.exists(toml_path):
        try:
            with open(toml_path, "rb") as f:
                secrets = tomllib.load(f)
            key = str(secrets.get("OPENAQ_API_KEY", "")).strip()
            if key:
                return key
        except Exception:
            pass

    raise DataFetchError(
        "No OpenAQ API key found. Please set OPENAQ_API_KEY in your environment "
        "or in .streamlit/secrets.toml."
    )


# ---------------------------------------------------------------------------
# 2. Fetch Single Sensor Data with Retry Logic (No Pacing Delay on Normal Path)
# ---------------------------------------------------------------------------
def _fetch_sensor_hours(
    station_id: int,
    station_name: str,
    pollutant: str,
    sensor_id: int,
    sensor_unit: str,
    dt_from_str: str,
    dt_to_str: str,
    api_key: str,
    req_counter: Dict[str, int],
    req_counter_lock: threading.Lock,
) -> Tuple[int, str, List[Tuple[datetime, float]], Optional[str], int]:
    """
    Fetch hourly readings for one sensor with retry logic for 429, 5xx, and timeouts.
    Runs concurrently in parallel without artificial sleep on the normal path.

    Returns:
      (station_id, pollutant, valid_readings_list, error_reason_or_None, dropped_outliers_count)
    """
    headers = {"X-API-Key": api_key}
    url = f"{BASE_URL}/sensors/{sensor_id}/hours"
    params = {
        "datetime_from": dt_from_str,
        "datetime_to":   dt_to_str,
        "limit":         1000,
    }

    results = []
    error_reason = None
    dropped_outliers = 0

    for attempt in range(2):  # 1 try + 1 retry
        with req_counter_lock:
            req_counter["count"] += 1

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT_S)

            if resp.status_code == 429:
                retry_after_str = resp.headers.get("Retry-After", "5")
                try:
                    retry_wait = max(int(retry_after_str), 5)
                except ValueError:
                    retry_wait = 5

                if attempt == 0:
                    time.sleep(retry_wait)
                    continue
                else:
                    error_reason = "HTTP 429 (Rate Limit after retry)"
                    break

            if resp.status_code >= 500:
                if attempt == 0:
                    time.sleep(3.0)
                    continue
                else:
                    error_reason = f"HTTP {resp.status_code} (Server Error)"
                    break

            resp.raise_for_status()
            payload = resp.json()
            results = payload.get("results", [])
            break

        except requests.exceptions.Timeout:
            if attempt == 0:
                time.sleep(3.0)
                continue
            error_reason = "Request timed out"
            break
        except requests.exceptions.RequestException as exc:
            error_reason = str(exc)
            break
        except Exception as exc:
            error_reason = str(exc)
            break

    if error_reason:
        return station_id, pollutant, [], error_reason, 0

    # Parse and clean values
    valid_readings: List[Tuple[datetime, float]] = []
    for item in results:
        val = item.get("value")
        if val is None:
            continue

        try:
            val = float(val)
        except (ValueError, TypeError):
            continue

        # Drop negative readings
        if val < 0.0:
            dropped_outliers += 1
            continue

        # Parse timestamp to Asia/Kolkata
        period = item.get("period", {})
        dt_from = period.get("datetimeFrom", {})
        local_str = dt_from.get("local")
        utc_str = dt_from.get("utc")
        dt_kolkata = None

        if local_str:
            try:
                dt_kolkata = datetime.fromisoformat(local_str)
                if dt_kolkata.tzinfo is None:
                    dt_kolkata = dt_kolkata.replace(tzinfo=KOLKATA_TZ)
                else:
                    dt_kolkata = dt_kolkata.astimezone(KOLKATA_TZ)
            except Exception:
                pass

        if dt_kolkata is None and utc_str:
            try:
                dt_kolkata = datetime.fromisoformat(utc_str.replace("Z", "+00:00")).astimezone(KOLKATA_TZ)
            except Exception:
                pass

        if dt_kolkata is None:
            continue

        # Unit conversion for NO2:
        # Convert ppb to ug/m3 assuming standard conditions (1 ppb = 1.88 ug/m3)
        if pollutant == "NO2" and "ppb" in str(sensor_unit).lower():
            val = val * NO2_PPB_TO_UGM3

        # Drop impossible outlier concentrations
        cutoff = OUTLIER_CUTOFFS.get(pollutant, 5000.0)
        if val > cutoff:
            dropped_outliers += 1
            continue

        valid_readings.append((dt_kolkata, val))

    return station_id, pollutant, valid_readings, None, dropped_outliers


# ---------------------------------------------------------------------------
# 3. Per-series "today" window helper
# ---------------------------------------------------------------------------
def _today_window_for_series(
    readings: List[Tuple[datetime, float]], now_kolkata: datetime
) -> Tuple[Optional[datetime], Optional[datetime], Optional[float], bool]:
    """
    For one station-pollutant series, return its own last-24-hour window.

    The window ends at the series' OWN latest reading, so a lagging station is
    not dropped just because another station reported more recently.

    Returns:
      (window_start, window_end, age_hours, is_fresh)
      is_fresh is False if the series is empty or its latest reading is older
      than MAX_STALE_HOURS.
    """
    if not readings:
        return None, None, None, False
    series_end = max(dt_val for dt_val, _ in readings)
    age_hours = (now_kolkata - series_end).total_seconds() / 3600.0
    series_start = series_end - timedelta(hours=24)
    is_fresh = age_hours <= MAX_STALE_HOURS
    return series_start, series_end, age_hours, is_fresh


# ---------------------------------------------------------------------------
# 4. Main Function: fetch_daily_pollutants_openaq
# ---------------------------------------------------------------------------
def fetch_daily_pollutants_openaq(past_days: int = 7) -> Tuple[pd.DataFrame, dict]:
    """
    Fetch recent pollutant concentrations for Delhi from OpenAQ v3 CPCB stations
    and aggregate hourly records into daily averages.

    Today's value uses, for each station and pollutant, that series' own last
    24 hours (ending at its own latest reading). Series whose latest reading is
    more than MAX_STALE_HOURS old are left out of today.

    Parameters:
    -----------
    past_days : int, default=7
        Number of complete past days to retrieve. Output contains `past_days`
        calendar days plus today's 24-hour rolling average (8 rows total for 7).

    Returns:
    --------
    Tuple[pd.DataFrame, dict]:
        - pd.DataFrame: Daily pollutant averages with DatetimeIndex named 'Date'
          and columns: ['PM2.5', 'PM10', 'NO2'] (all in ug/m3).
        - dict: Comprehensive metadata (source, station counts, etc.).
    """
    start_time = time.time()
    api_key = load_api_key()

    # Read stations definition
    if not os.path.exists(STATIONS_FILE):
        raise DataFetchError(
            f"Stations configuration file not found at: {STATIONS_FILE}. "
            "Please run src/discover_stations.py first."
        )

    try:
        with open(STATIONS_FILE, "r", encoding="utf-8") as f:
            stations_data = json.load(f)
        stations = stations_data.get("stations", [])
    except Exception as exc:
        raise DataFetchError(f"Failed to read stations configuration: {exc}") from exc

    if not stations:
        raise DataFetchError("Stations configuration contains 0 stations.")

    now_utc = datetime.now(tz=timezone.utc)
    now_kolkata = datetime.now(tz=KOLKATA_TZ)
    today_date = now_kolkata.date()

    # Query range: 9 days back in UTC ensures complete coverage across timezones
    dt_from_str = (now_utc - timedelta(days=9)).strftime("%Y-%m-%dT%H:%M:%SZ")
    dt_to_str = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    req_counter = {"count": 0}
    req_counter_lock = threading.Lock()

    # Prepare parallel tasks for all 12 stations x 3 pollutants (36 tasks)
    pollutant_mapping = {
        "pm25": "PM2.5",
        "pm10": "PM10",
        "no2":  "NO2",
    }

    tasks = []
    station_cluster_sizes: Dict[int, int] = {}

    for st in stations:
        st_id = st["id"]
        st_name = st.get("name", f"Station {st_id}")
        cluster_size = st.get("cluster_size", 1)
        station_cluster_sizes[st_id] = cluster_size

        sensors = st.get("sensors", {})
        for p_key, p_name in pollutant_mapping.items():
            s_info = sensors.get(p_key)
            if not s_info:
                continue
            sensor_id = s_info.get("sensor_id")
            sensor_unit = s_info.get("units", "ug/m3")
            if sensor_id:
                tasks.append((st_id, st_name, p_name, sensor_id, sensor_unit))

    # Execute requests with at most 4 worker threads concurrently
    raw_readings: Dict[Tuple[int, str], List[Tuple[datetime, float]]] = {}
    skipped_sensors = []
    total_dropped_outliers = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(
                _fetch_sensor_hours,
                st_id,
                st_name,
                p_name,
                s_id,
                s_unit,
                dt_from_str,
                dt_to_str,
                api_key,
                req_counter,
                req_counter_lock,
            ): (st_id, st_name, p_name, s_id)
            for (st_id, st_name, p_name, s_id, s_unit) in tasks
        }

        for fut in as_completed(futures):
            st_id, st_name, p_name, s_id = futures[fut]
            try:
                ret_st_id, ret_pname, readings, err, dropped = fut.result()
                total_dropped_outliers += dropped
                if err:
                    skipped_sensors.append({
                        "station_id": st_id,
                        "station_name": st_name,
                        "pollutant": p_name,
                        "sensor_id": s_id,
                        "reason": err,
                    })
                else:
                    raw_readings[(ret_st_id, ret_pname)] = readings
            except Exception as exc:
                skipped_sensors.append({
                    "station_id": st_id,
                    "station_name": st_name,
                    "pollutant": p_name,
                    "sensor_id": s_id,
                    "reason": str(exc),
                })

    # Reference time only (shown in metadata). It no longer decides which
    # stations count toward today; each series uses its own window.
    latest_per_series = [max(dt for dt, _ in rd) for rd in raw_readings.values() if rd]
    if latest_per_series:
        window_end = sorted(latest_per_series)[len(latest_per_series) // 2]
    else:
        window_end = now_kolkata

    # List of days to report: past_days complete past days + today
    past_date_list = [today_date - timedelta(days=i) for i in range(past_days, 0, -1)]
    all_dates = past_date_list + [today_date]

    # Daily mean per station and pollutant:
    # station_daily[day][pollutant][station_id] = float_mean
    station_daily: Dict[object, Dict[str, Dict[int, float]]] = {
        d: {"PM2.5": {}, "PM10": {}, "NO2": {}} for d in all_dates
    }

    # Per-series today window info, kept for the display and freshness sections
    series_window_info: Dict[Tuple[int, str], Dict[str, object]] = {}

    for (st_id, p_name), readings in raw_readings.items():
        if not readings:
            continue

        # 1. Complete past calendar days (needs >= 18 hourly values)
        day_buckets: Dict[object, List[float]] = {d: [] for d in past_date_list}
        for dt_val, val in readings:
            d = dt_val.date()
            if d in day_buckets:
                day_buckets[d].append(val)

        for d, vals in day_buckets.items():
            if len(vals) >= 18:
                station_daily[d][p_name][st_id] = float(np.mean(vals))

        # 2. Today: this series' own last 24 hours, ending at its own latest reading.
        s_start, s_end, s_age, s_fresh = _today_window_for_series(readings, now_kolkata)
        today_vals: List[float] = []
        today_hours = 0
        if s_start is not None:
            today_vals = [v for dt_val, v in readings if s_start < dt_val <= s_end]
            today_hours = len(today_vals)

        series_window_info[(st_id, p_name)] = {
            "window_start": s_start,
            "window_end": s_end,
            "age_hours": s_age,
            "is_fresh": s_fresh,
            "hours": today_hours,
        }

        if s_fresh and today_hours >= 18:
            station_daily[today_date][p_name][st_id] = float(np.mean(today_vals))

    # 5. Compute cluster-size-weighted city average per day per pollutant.
    # OUTLIER RULE (fixed in advance, not tuned to results):
    #   For PM10 and NO2, a station's daily mean is excluded from the city mean
    #   if it is more than 3x the median of all stations' means that day.
    #   Requires at least 3 stations to apply. Minimum 6 stations after exclusion.
    OUTLIER_MEDIAN_FACTOR = 3.0
    station_names = {s["id"]: s.get("name", f"Station {s['id']}") for s in stations}
    excluded_stations = []
    daily_city_rows = []
    n_stations_per_day = {}

    for d in all_dates:
        row_dict = {}
        stations_for_day = set()

        for p_name in ["PM2.5", "PM10", "NO2"]:
            st_means = dict(station_daily[d][p_name])

            if p_name in ("PM10", "NO2") and len(st_means) >= 3:
                median_val = float(np.median(list(st_means.values())))
                if median_val > 0:
                    for s_id, val in list(st_means.items()):
                        if val > OUTLIER_MEDIAN_FACTOR * median_val:
                            del st_means[s_id]
                            excluded_stations.append({
                                "date": str(d),
                                "station_id": s_id,
                                "station_name": station_names.get(s_id, str(s_id)),
                                "pollutant": p_name,
                                "value": round(val, 1),
                                "median_of_stations": round(median_val, 1),
                                "reason": f"more than {OUTLIER_MEDIAN_FACTOR:.0f}x the station median",
                            })

            stations_for_day.update(st_means.keys())

            if len(st_means) >= 6:
                total_weight = sum(station_cluster_sizes.get(s_id, 1) for s_id in st_means)
                weighted_sum = sum(
                    val * station_cluster_sizes.get(s_id, 1) for s_id, val in st_means.items()
                )
                city_val = weighted_sum / total_weight if total_weight > 0 else np.nan
                row_dict[p_name] = round(city_val, 1)
            else:
                row_dict[p_name] = np.nan

        daily_city_rows.append(row_dict)
        n_stations_per_day[str(d)] = len(stations_for_day)

    # Build final DataFrame
    df_daily = pd.DataFrame(daily_city_rows, index=pd.DatetimeIndex(all_dates, name="Date"))

    # Verify if any data was obtained
    if df_daily["PM2.5"].isna().all() and df_daily["PM10"].isna().all():
        raise DataFetchError(
            "OpenAQ data fetch succeeded, but fewer than 6 stations met the 18-hour "
            "completeness requirement across the requested dates."
        )

    elapsed_s = round(time.time() - start_time, 2)
    today_stations_used = n_stations_per_day.get(str(today_date), 0)

    # Detailed contribution status for today, per station (own 24-hour windows)
    today_station_details = []
    for st in stations:
        st_id = st["id"]
        st_name = st.get("name", f"Station {st_id}")
        hours = {p: series_window_info.get((st_id, p), {}).get("hours", 0)
                 for p in ["PM2.5", "PM10", "NO2"]}
        has_data = any(h > 0 for h in hours.values())
        st_means_today = [p for p in ["PM2.5", "PM10", "NO2"] if st_id in station_daily[today_date][p]]
        contributed = len(st_means_today) > 0

        today_station_details.append({
            "id": st_id,
            "name": st_name,
            "has_data": has_data,
            "contributed": contributed,
            "pm25_hours": hours["PM2.5"],
            "pm10_hours": hours["PM10"],
            "no2_hours": hours["NO2"],
            "pollutants_qualified": st_means_today,
        })

    # Freshness metadata: per station, using each series' own latest reading
    station_latest_times = {}
    all_used_timestamps = []
    station_ages_hours = []

    for st in stations:
        st_id = st["id"]
        per_pollutant_ts = {}
        station_ts_candidates = []
        for p_name in ["PM2.5", "PM10", "NO2"]:
            info = series_window_info.get((st_id, p_name))
            if info and info["window_end"] is not None:
                per_pollutant_ts[p_name] = info["window_end"].strftime("%Y-%m-%d %H:%M IST")
                if st_id in station_daily[today_date][p_name]:
                    all_used_timestamps.append(info["window_end"])
                    station_ts_candidates.append(info["window_end"])
            else:
                per_pollutant_ts[p_name] = None

        station_latest_times[st_id] = per_pollutant_ts
        if station_ts_candidates:
            st_latest_dt = max(station_ts_candidates)
            station_ages_hours.append((now_kolkata - st_latest_dt).total_seconds() / 3600.0)

    if all_used_timestamps:
        latest_data_dt = max(all_used_timestamps)
        latest_data_time_ist = latest_data_dt.strftime("%Y-%m-%d %H:%M IST")
        data_age_hours = round((now_kolkata - latest_data_dt).total_seconds() / 3600.0, 1)
    else:
        latest_data_time_ist = None
        data_age_hours = None

    station_age_median_hours = (
        round(float(np.median(station_ages_hours)), 1) if station_ages_hours else None
    )

    metadata = {
        "today_date": str(today_date),
        "window_end": window_end.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_data_time_ist": latest_data_time_ist,
        "data_age_hours": data_age_hours,
        "station_latest_times": station_latest_times,
        "station_age_median_hours": station_age_median_hours,
        "source": "OpenAQ (CPCB stations)",
        "n_stations_total": len(stations),
        "n_stations_used_today": int(today_stations_used),
        "n_stations_per_day": n_stations_per_day,
        "today_station_details": today_station_details,
        "skipped_sensors": skipped_sensors,
        "dropped_outliers": total_dropped_outliers,
        "excluded_stations": excluded_stations,
        "requests_made": req_counter["count"],
        "seconds_elapsed": elapsed_s,
        "is_partial_day": False,
        "hours_elapsed_today": 24,
        "last_updated": now_kolkata.strftime("%Y-%m-%d %H:%M:%S"),
    }

    return df_daily, metadata


# ---------------------------------------------------------------------------
# 5. CLI Test / Verification Entry Point
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("OpenAQ v3 Live Pollutant Fetcher (CPCB Stations Test - Step E)")
    print("=" * 80)

    try:
        df_daily, meta = fetch_daily_pollutants_openaq(past_days=7)
    except DataFetchError as exc:
        print(f"\n[ERROR] DataFetchError: {exc}")
        return
    except Exception as exc:
        print(f"\n[UNEXPECTED ERROR] {exc}")
        return

    print("\n[SUCCESS] 8-Day Daily Pollutants (Cluster-Weighted City Mean):")
    print("-" * 80)
    print(
        f"{'Date':<12}  {'PM2.5 (ug/m3)':>14}  {'PM10 (ug/m3)':>13}  "
        f"{'NO2 (ug/m3)':>12}  {'Stations':>9}"
    )
    print("-" * 80)

    for dt_idx, row in df_daily.iterrows():
        d_str = dt_idx.strftime("%Y-%m-%d")
        pm25 = f"{row['PM2.5']:>14.1f}" if not pd.isna(row['PM2.5']) else f"{'NaN':>14}"
        pm10 = f"{row['PM10']:>13.1f}" if not pd.isna(row['PM10']) else f"{'NaN':>13}"
        no2  = f"{row['NO2']:>12.1f}"  if not pd.isna(row['NO2'])  else f"{'NaN':>12}"
        n_st = meta['n_stations_per_day'].get(d_str, 0)
        print(f"{d_str:<12}  {pm25}  {pm10}  {no2}  {n_st:>9}")
    print("-" * 80)

    # Station contributions for today (own 24-hour window per station)
    print("\nToday's (Last 24h, per-station window) Station Data Contribution:")
    print("-" * 85)
    for s in meta.get("today_station_details", []):
        data_flag = "YES" if s["has_data"] else "NO"
        contrib_flag = "CONTRIBUTED (>=18h)" if s["contributed"] else "EXCLUDED (<18h/stale)"
        if not s["has_data"]:
            contrib_flag = "NO DATA"
        print(
            f"  * {s['name'][:35]:<35} (ID {s['id']:>6}): Data: {data_flag:<3} -> {contrib_flag:<22} "
            f"[PM2.5: {s['pm25_hours']:>2}h, PM10: {s['pm10_hours']:>2}h, NO2: {s['no2_hours']:>2}h]"
        )
    print("-" * 85)
    print(f"Total stations contributing to today's value: {meta['n_stations_used_today']} of {meta['n_stations_total']}.")

    # AQI Calculation per day using CPCB breakpoints
    try:
        from src.aqi_calc import calculate_aqi

        print("\nCPCB National AQI Evaluation (PM2.5, PM10, NO2):")
        print("-" * 80)
        print(
            f"{'Date':<12}  {'AQI':>6}  {'Category':<16}  {'Dominant':<10}  Sub-Indices"
        )
        print("-" * 80)

        for dt_idx, row in df_daily.iterrows():
            d_str = dt_idx.strftime("%Y-%m-%d")
            val_dict = {
                "PM2.5": row["PM2.5"],
                "PM10":  row["PM10"],
                "NO2":   row["NO2"],
            }
            res = calculate_aqi(val_dict, verbose=False, min_pollutants=3)
            if res:
                aqi_val = res["aqi"]
                cat = res["category"]
                dom = res["dominant_pollutant"]
                subs = ", ".join(f"{k}:{v:.0f}" for k, v in res.get("sub_indices", {}).items())
                print(f"{d_str:<12}  {aqi_val:>6}  {cat:<16}  {dom:<10}  {subs}")
            else:
                print(f"{d_str:<12}  {'N/A':>6}  {'Insufficient Data':<16}  {'-':<10}")
        print("-" * 80)
    except Exception as exc:
        print(f"\n[AQI Calculation Note] Could not calculate AQI: {exc}")

    # Metadata printout
    print("\nMetadata Summary:")
    print(f"  Source:               {meta['source']}")
    print(f"  Total Stations:       {meta['n_stations_total']}")
    print(f"  Used Today:           {meta['n_stations_used_today']}")
    print(f"  Window End (Latest):  {meta['window_end']}")
    print(f"  Latest Data (IST):    {meta['latest_data_time_ist']}")
    print(f"  Data Age (hours):     {meta['data_age_hours']}")
    print(f"  Median Station Age:   {meta['station_age_median_hours']}h")
    print(f"  Dropped Outliers:     {meta['dropped_outliers']}")
    for ex in meta.get("excluded_stations", []):
        print(f"  Excluded: {ex['date']} {ex['pollutant']} {ex['station_name']} = {ex['value']} (median {ex['median_of_stations']})")
    print(f"  API Requests Made:    {meta['requests_made']}")
    print(f"  Time Elapsed:         {meta['seconds_elapsed']}s")
    print(f"  Skipped Sensors:      {len(meta['skipped_sensors'])}")
    if meta['skipped_sensors']:
        for s in meta['skipped_sensors']:
            print(f"    * Station {s['station_id']} ({s['station_name']}) - {s['pollutant']}: {s['reason']}")
    print("=" * 80)
    print("=" * 80)


if __name__ == "__main__":
    main()