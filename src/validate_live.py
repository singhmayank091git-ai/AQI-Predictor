"""
Validation Script: Live Open-Meteo Pollutants vs CPCB AQI Calculation.

Fetches the last 8 days of daily pollutant averages for Delhi using
fetch_daily_pollutants from src/data_fetch.py.
Calculates and compares AQI and dominant pollutant using:
(a) All six pollutants (PM2.5, PM10, NO2, SO2, CO, O3)
(b) Three core pollutants (PM2.5, PM10, NO2)
"""

import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_fetch import fetch_daily_pollutants, DataFetchError
from src.aqi_calc import calculate_aqi


def run_live_comparison():
    """
    Fetch live daily pollutant averages and print comparison table of AQI values.
    """
    print("=" * 75)
    print("LIVE AIR QUALITY COMPARISON (OPEN-METEO -> CPCB AQI)")
    print("=" * 75)
    print("Fetching live air quality data from Open-Meteo API for Delhi...")

    try:
        df_daily, metadata = fetch_daily_pollutants()
    except DataFetchError as e:
        print(f"[Live Fetch Error] Failed to fetch live data: {e}")
        return

    print(f"Data retrieved successfully. Last updated: {metadata.get('last_updated', 'N/A')}")
    print(f"Total days fetched: {metadata.get('total_days_fetched', len(df_daily))}")
    if metadata.get("is_partial_day"):
        print(f"Note: Today ({metadata.get('today_date')}) is in progress ({metadata.get('hours_elapsed_today')} hrs elapsed).")
    print("-" * 75)

    print(f"{'Date':<12} | {'(a) All 6 Pollutants':<28} | {'(b) PM2.5, PM10, NO2':<28} | Diff")
    print(f"{'':<12} | {'AQI (Category, Dominant)':<28} | {'AQI (Category, Dominant)':<28} |")
    print("-" * 75)

    for date_idx, row in df_daily.iterrows():
        date_str = date_idx.strftime("%Y-%m-%d")

        # (a) All 6 pollutants
        dict_all = {
            "PM2.5": row.get("PM2.5"),
            "PM10": row.get("PM10"),
            "NO2": row.get("NO2"),
            "SO2": row.get("SO2"),
            "CO": row.get("CO"),
            "O3": row.get("O3"),
        }
        res_all = calculate_aqi(dict_all, verbose=False)

        # (b) 3 pollutants
        dict_3 = {
            "PM2.5": row.get("PM2.5"),
            "PM10": row.get("PM10"),
            "NO2": row.get("NO2"),
        }
        res_3 = calculate_aqi(dict_3, verbose=False)

        if res_all:
            desc_a = f"{res_all['aqi']} ({res_all['category'][:4]}., {res_all['dominant_pollutant']})"
        else:
            desc_a = "N/A"

        if res_3:
            desc_b = f"{res_3['aqi']} ({res_3['category'][:4]}., {res_3['dominant_pollutant']})"
        else:
            desc_b = "N/A"

        if res_all and res_3:
            diff = res_all["aqi"] - res_3["aqi"]
            diff_str = f"{diff:+d}" if diff != 0 else "0"
        else:
            diff_str = "N/A"

        print(f"{date_str:<12} | {desc_a:<28} | {desc_b:<28} | {diff_str}")

    print("=" * 75)
    print("Interpretation:")
    print("- 'Diff' shows (All 6 AQI - 3 Pollutant AQI).")
    print("- When Diff is 0, the dominant pollutant is already captured by PM2.5, PM10, or NO2.")
    print("- In Delhi, particulate matter (PM2.5 / PM10) is almost always the dominant driver.")


if __name__ == "__main__":
    run_live_comparison()
