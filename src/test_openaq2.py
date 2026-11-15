"""
test_openaq2.py  --  Step C: OpenAQ v3 deep-dive for specific Delhi stations.

What this script does (plain English):
  1. Loads the API key the same safe way as test_openaq.py (env var or secrets.toml).
  2. For 3 known CPCB/DPCC stations, fetches the sensor list and shows every sensor
     clearly — which is PM2.5, PM10, NO2, and what unit each is in.
  3. For PM2.5, PM10 and NO2 (using the actual sensor ids found in step 1, not
     hard-coded parameter ids), fetches 9 days of hourly data from the
     GET /v3/sensors/{sensor_id}/hours endpoint.
  4. Converts timestamps to IST, groups by Indian calendar day, and prints daily
     means only for days with >= 18 hourly values (so partial days don't mislead).
  5. Prints the city average across all three stations.
  6. Filters the broader 25 km search results to find fresh CPCB/DPCC-only stations.
  7. Prints rate-limit budget at the end.

Run:  python src/test_openaq2.py
"""

import sys
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict
import json

# ---------------------------------------------------------------------------
# Reuse helpers from test_openaq.py (key loader, HTTP get, rate-limit store,
# fetch_locations, parse_last_dt, hours_ago constants).
# We import the module directly; Python finds it because both files are in src/.
# ---------------------------------------------------------------------------
# Make sure src/ is on the path when running from the project root.
sys.path.insert(0, os.path.dirname(__file__))

import test_openaq as _base   # noqa: E402  (import after sys.path tweak)

# Grab shared objects so callers don't need to prefix everything.
load_api_key    = _base.load_api_key
get             = _base.get           # also updates _base._rate_limit_info
parse_last_dt   = _base.parse_last_dt
hours_ago       = _base.hours_ago
fetch_locations = _base.fetch_locations
BASE_URL        = _base.BASE_URL
IST             = _base.IST
FRESH_HOURS     = _base.FRESH_HOURS

# ---------------------------------------------------------------------------
# Constants for this script
# ---------------------------------------------------------------------------

# Three well-known CPCB/DPCC regulatory stations in Delhi (OpenAQ location ids).
# Source: OpenAQ explore.openaq.org search results for Delhi.
TARGET_LOCATIONS = [
    {"id": 5613, "label": "ITO, New Delhi - CPCB"},
    {"id": 235,  "label": "Anand Vihar, New Delhi - DPCC"},
    {"id": 17,   "label": "R K Puram, Delhi - DPCC"},
]

# Parameter names we care about (must match OpenAQ's parameter.name strings).
WANTED_PARAMS  = {"pm25", "pm10", "no2"}
PARAM_DISPLAY  = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2"}

# Daily-mean quality gate: skip a day if fewer than this many hourly readings.
MIN_HOURS_FOR_DAILY_MEAN = 18   # out of 24

# How many days of hourly data to fetch.
DAYS_BACK = 9


# ---------------------------------------------------------------------------
# STEP 1 — Fetch sensor list for a location
# ---------------------------------------------------------------------------

def fetch_sensors(loc_id: int, headers: dict) -> list[dict]:
    """
    Return every sensor at a location using GET /v3/locations/{id}/sensors.

    The response has a 'results' array; each item has:
      id, name, parameter.id, parameter.name, parameter.units,
      parameter.displayName, datetimeLast
    """
    data = get(
        url=f"{BASE_URL}/locations/{loc_id}/sensors",
        params={"limit": 100},
        headers=headers,
    )
    return data.get("results", [])


def print_sensor_table(loc_id: int, label: str, sensors: list[dict]) -> dict[str, int]:
    """
    Print a table of all sensors at this location.

    Returns a dict {param_name_lower: sensor_id} for PM2.5, PM10 and NO2 only,
    so the caller knows which sensor_id to use for each pollutant.
    """
    print(f"\n{'='*70}")
    print(f"Location id={loc_id}  |  {label}")
    print(f"{'='*70}")
    print(f"  {'Sensor ID':>10}  {'Param ID':>9}  {'param.name':<12}  {'units':<12}  {'displayName':<14}  Last reading (UTC)")
    print(f"  {'-'*9}  {'-'*8}  {'-'*11}  {'-'*11}  {'-'*13}  {'-'*22}")

    poll_sensors: dict[str, int] = {}   # param_name_lower -> sensor_id

    for s in sensors:
        p     = s.get("parameter", {})
        sid   = s.get("id", "?")
        pid   = p.get("id", "?")
        pname = p.get("name", "?")          # e.g. "pm25"
        units = p.get("units", "?")
        dname = p.get("displayName") or "-"
        last_utc = (s.get("datetimeLast") or {}).get("utc", "unknown")

        # Mark the ones we care about
        tag = ""
        if pname in WANTED_PARAMS:
            poll_sensors[pname] = sid
            tag = f"  <-- {PARAM_DISPLAY[pname]}"

        print(f"  {sid:>10}  {pid:>9}  {pname:<12}  {units:<12}  {dname:<14}  {last_utc}{tag}")

    # Summary of what we found / what's missing
    print()
    for pname in sorted(WANTED_PARAMS):
        if pname in poll_sensors:
            print(f"  [FOUND]   {PARAM_DISPLAY[pname]:>6}  ->  sensor_id = {poll_sensors[pname]}")
        else:
            print(f"  [MISSING] {PARAM_DISPLAY[pname]:>6}  -- no sensor at this location for this pollutant")

    return poll_sensors


# ---------------------------------------------------------------------------
# STEP 2 — Fetch hourly data for one sensor (last N days)
# ---------------------------------------------------------------------------

def fetch_hourly(sensor_id: int, days_back: int, headers: dict) -> list[dict]:
    """
    Fetch hourly aggregated measurements using GET /v3/sensors/{sensor_id}/hours.

    Parameters confirmed from docs.openaq.org:
      datetime_from  -- ISO-8601 date/datetime string
      datetime_to    -- ISO-8601 date/datetime string
      limit          -- rows per page (max 1000)
      page           -- page number

    The endpoint returns pre-computed hourly means.
    Each result has: value, period.datetimeFrom.{utc,local}, coverage.

    We page through until we have all rows or hit an empty page.
    """
    now_utc  = datetime.now(tz=timezone.utc)
    dt_from  = (now_utc - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    dt_to    = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    all_rows = []
    page     = 1

    while True:
        response_obj = _base.get.__wrapped__ if hasattr(_base.get, "__wrapped__") else None

        # We need the raw response object to print HTTP status.
        # Since _base.get() returns parsed JSON, we re-implement the call here
        # just to capture the status code, then fall through to the JSON.
        import requests as _requests
        raw = _requests.get(
            f"{BASE_URL}/sensors/{sensor_id}/hours",
            params={
                "datetime_from": dt_from,
                "datetime_to":   dt_to,
                "limit":         1000,
                "page":          page,
            },
            headers=headers,
            timeout=_base.REQUEST_TIMEOUT_S,
        )

        # Update rate-limit info (same dict _base.get() uses)
        for header in raw.headers:
            if "ratelimit" in header.lower():
                _base._rate_limit_info[header] = raw.headers[header]

        print(
            f"    [HTTP {raw.status_code}] sensor_id={sensor_id}  page={page}  "
            f"rows={len(raw.json().get('results', [])) if raw.ok else 'n/a'}"
        )

        if raw.status_code == 429:
            retry_after = raw.headers.get("Retry-After", "unknown")
            print(f"\n[ERROR] Rate limit hit (HTTP 429). Try again in {retry_after} s.")
            sys.exit(1)

        if not raw.ok:
            print(f"    [WARN] Non-200 response. Body (no secrets): {raw.text[:400]}")
            break

        data    = raw.json()
        results = data.get("results", [])

        if not results:
            # If first page is empty, still show raw response so we can diagnose
            if page == 1:
                safe_body = json.dumps(data, indent=2)[:800]
                print(f"    [RAW RESPONSE - 0 rows on page 1]:\n{safe_body}")
            break

        all_rows.extend(results)

        # Stop paging when we've collected all available rows
        found = data.get("meta", {}).get("found", 0)
        if len(all_rows) >= found or not results:
            break
        page += 1

    return all_rows


# ---------------------------------------------------------------------------
# STEP 3 — Convert to IST and compute daily means
# ---------------------------------------------------------------------------

def hourly_rows_to_daily_means(
    rows: list[dict],
    min_hours: int = MIN_HOURS_FOR_DAILY_MEAN,
) -> dict[str, dict]:
    """
    Group hourly rows by IST calendar date and compute daily means.

    Uses period.datetimeFrom.local if available (already in station's local time
    from the API), otherwise falls back to converting the UTC timestamp to IST.

    Returns:
        {
          "YYYY-MM-DD": {"mean": float, "n_hours": int},
          ...
        }
    Only days with n_hours >= min_hours are included.
    """
    # Accumulate sum and count per IST date
    day_sums:   dict[str, float] = defaultdict(float)
    day_counts: dict[str, int]   = defaultdict(int)

    for row in rows:
        value = row.get("value")
        if value is None:
            continue

        period  = row.get("period", {})
        dt_from = period.get("datetimeFrom", {})

        # Prefer local time (station-local), which for Indian stations = IST.
        local_str = dt_from.get("local")
        utc_str   = dt_from.get("utc")

        ist_date: str | None = None

        if local_str:
            # e.g. "2024-11-10T08:30:00+05:30"  — take first 10 chars
            ist_date = local_str[:10]
        elif utc_str:
            # Convert UTC -> IST manually
            try:
                utc_dt   = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
                ist_dt   = utc_dt.astimezone(IST)
                ist_date = ist_dt.strftime("%Y-%m-%d")
            except ValueError:
                continue

        if ist_date is None:
            continue

        day_sums[ist_date]   += float(value)
        day_counts[ist_date] += 1

    # Build result, applying quality gate
    result: dict[str, dict] = {}
    for date_str, n in day_counts.items():
        if n >= min_hours:
            result[date_str] = {
                "mean":    round(day_sums[date_str] / n, 1),
                "n_hours": n,
            }

    return result


# ---------------------------------------------------------------------------
# STEP 4 — Print per-location daily table
# ---------------------------------------------------------------------------

def print_daily_table(
    loc_id: int,
    label: str,
    all_dates: list[str],
    daily_by_pollutant: dict[str, dict],   # {param_name: {date: {mean, n_hours}}}
) -> dict[str, dict]:
    """
    Print one table: date | PM2.5 | PM10 | NO2 | hour-counts.

    Returns the data dict so the caller can compute city averages.
    """
    print(f"\n--- {label} (id={loc_id}) ---")
    header = (
        f"{'Date':<12}  "
        f"{'PM2.5':>10}  {'(h)':>4}  "
        f"{'PM10':>10}  {'(h)':>4}  "
        f"{'NO2':>10}  {'(h)':>4}  "
        f"Note"
    )
    print(header)
    print("-" * 75)

    for date_str in all_dates:
        pm25_d = daily_by_pollutant["pm25"].get(date_str)
        pm10_d = daily_by_pollutant["pm10"].get(date_str)
        no2_d  = daily_by_pollutant["no2"].get(date_str)

        def fmt_val(d):
            if d is None:
                return f"{'---':>10}  {'':>4}"
            return f"{d['mean']:>10.1f}  {d['n_hours']:>4}"

        notes = []
        if pm25_d and pm25_d["mean"] > 500:
            notes.append("PM2.5 high")
        if pm10_d and pm10_d["mean"] > 600:
            notes.append("PM10 high")
        if no2_d and no2_d["mean"] > 400:
            notes.append("NO2 high?")

        note_str = ", ".join(notes) if notes else ""
        print(
            f"{date_str:<12}  "
            f"{fmt_val(pm25_d)}  "
            f"{fmt_val(pm10_d)}  "
            f"{fmt_val(no2_d)}  "
            f"{note_str}"
        )

    print(f"Units: PM2.5, PM10, NO2 all in µg/m³.  "
          f"(h) = number of hourly readings that day.  "
          f"Days with < {MIN_HOURS_FOR_DAILY_MEAN} h shown as ---.")

    return daily_by_pollutant


# ---------------------------------------------------------------------------
# STEP 5 — City average
# ---------------------------------------------------------------------------

def print_city_average(
    all_dates: list[str],
    all_station_data: list[dict],   # list of daily_by_pollutant dicts per station
    station_labels: list[str],
) -> None:
    """
    For each date, average the daily means across stations that have data.
    Only average if at least 1 station has a value for that day.
    """
    print(f"\n{'='*70}")
    print("CITY AVERAGE  (mean of available stations per day)")
    print(f"{'='*70}")
    print(f"Stations included: {', '.join(station_labels)}")
    print()
    print(f"{'Date':<12}  {'PM2.5 µg/m³':>14}  {'(n stations)':>13}  "
          f"{'PM10 µg/m³':>12}  {'(n)':>4}  "
          f"{'NO2 µg/m³':>11}  {'(n)':>4}")
    print("-" * 80)

    for date_str in all_dates:
        row_parts = {}
        for pname in ["pm25", "pm10", "no2"]:
            vals = [
                sd[pname][date_str]["mean"]
                for sd in all_station_data
                if date_str in sd.get(pname, {})
            ]
            row_parts[pname] = (round(sum(vals) / len(vals), 1), len(vals)) if vals else (None, 0)

        def fmt(pair):
            val, n = pair
            if val is None:
                return f"{'---':>14}  {'':>13}"
            return f"{val:>14.1f}  {n:>13}"

        pm25_str = fmt(row_parts["pm25"])
        pm10_str = f"{row_parts['pm10'][0]:>12.1f}  {row_parts['pm10'][1]:>4}" if row_parts["pm10"][0] is not None else f"{'---':>12}  {'':>4}"
        no2_str  = f"{row_parts['no2'][0]:>11.1f}  {row_parts['no2'][1]:>4}"  if row_parts["no2"][0]  is not None else f"{'---':>11}  {'':>4}"

        print(f"{date_str:<12}  {pm25_str}  {pm10_str}  {no2_str}")


# ---------------------------------------------------------------------------
# STEP 6 — Filter broader 25 km search for fresh CPCB stations
# ---------------------------------------------------------------------------

EXCLUDE_PROVIDERS = {"airgradient", "airnow"}
EXCLUDE_NAMES     = {"noida", "ghaziabad", "faridabad", "gurugram"}


def print_fresh_cpcb_stations(headers: dict) -> None:
    """
    Re-run the 25 km search and filter to Delhi CPCB/DPCC stations only.

    Keeps locations where:
      - name contains "Delhi" (case-insensitive)
      - last reading is within 24 hours
      - provider is NOT in EXCLUDE_PROVIDERS
      - name does NOT contain any word in EXCLUDE_NAMES
    Does NOT fetch any measurements — just lists them.
    """
    print(f"\n{'='*70}")
    print("STEP 6 — Fresh CPCB/DPCC-ish stations in the 25 km search")
    print(f"{'='*70}")
    print("Fetching full 25 km location list (may take a moment) ...")

    raw_locs = fetch_locations(headers)
    now_utc  = datetime.now(tz=timezone.utc)

    kept = []
    for loc in raw_locs:
        name     = loc.get("name", "") or ""
        provider = (loc.get("provider") or {}).get("name", "") or ""

        # Must contain "Delhi"
        if "delhi" not in name.lower():
            continue

        # Exclude by provider
        if provider.lower() in EXCLUDE_PROVIDERS:
            continue

        # Exclude by city-name substrings in the station name
        name_lower = name.lower()
        if any(excl in name_lower for excl in EXCLUDE_NAMES):
            continue

        # Must have a reading within 24 hours
        last_dt = parse_last_dt(loc)
        h_ago   = hours_ago(last_dt)
        if h_ago is None or h_ago > FRESH_HOURS:
            continue

        kept.append((loc, h_ago, provider))

    print(f"\nFresh Delhi CPCB/DPCC stations (< 24 h): {len(kept)}\n")
    if kept:
        print(f"  {'ID':>8}  {'Name':<35}  {'Provider':<20}  {'Hours ago':>10}")
        print(f"  {'-'*8}  {'-'*34}  {'-'*19}  {'-'*10}")
        for loc, h_ago, provider in sorted(kept, key=lambda x: x[1]):
            print(
                f"  {loc['id']:>8}  {loc.get('name','')[:35]:<35}  "
                f"{provider[:20]:<20}  {h_ago:>9.1f} h"
            )
    else:
        print("  (None found — all Delhi stations may be stale or excluded.)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run all six steps.

    Request budget (approximate):
      Step 1: 3 requests (one per location sensor list)
      Step 2: up to 3 requests per pollutant per station = up to 27, but
              9 days × 24 h = 216 rows max per sensor, well within limit=1000,
              so realistically 1 page per sensor = 9 requests
      Step 6: 1-2 requests (paged 25 km search, cached from step_b if same run)
      Total: ~12-14 requests
    """
    # ---- Key ----
    api_key = load_api_key()
    headers = {"X-API-Key": api_key}   # never printed

    # Build date list for the last DAYS_BACK calendar days in IST
    now_ist   = datetime.now(tz=IST)
    all_dates = [
        (now_ist - timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(DAYS_BACK - 1, -1, -1)
    ]
    print(f"\n[INFO] Date range (IST): {all_dates[0]}  to  {all_dates[-1]}")
    print(f"[INFO] Daily mean requires >= {MIN_HOURS_FOR_DAILY_MEAN} hourly readings per day.")

    # ================================================================
    # STEP 1 — Sensor lists
    # ================================================================
    print(f"\n{'='*70}")
    print("STEP 1 — Sensor inventory for each target location")
    print(f"{'='*70}")

    # poll_map: location_id -> {param_name_lower: sensor_id}
    poll_map: dict[int, dict[str, int]] = {}

    for loc_info in TARGET_LOCATIONS:
        loc_id = loc_info["id"]
        label  = loc_info["label"]
        print(f"\n  Fetching sensors for location {loc_id} ({label}) ...")
        sensors = fetch_sensors(loc_id, headers)
        if not sensors:
            print(f"  [WARN] No sensors returned for location {loc_id}.")
            poll_map[loc_id] = {}
        else:
            poll_map[loc_id] = print_sensor_table(loc_id, label, sensors)

    # ================================================================
    # STEP 2 & 3 — Hourly data -> IST daily means
    # ================================================================
    print(f"\n{'='*70}")
    print("STEP 2 — Fetching 9 days of hourly data  (GET /v3/sensors/<id>/hours)")
    print(f"{'='*70}")
    print(f"  Endpoint: {BASE_URL}/sensors/<sensor_id>/hours")
    print(f"  Params  : datetime_from, datetime_to (ISO-8601), limit=1000, page=N")
    print()

    # all_station_data: list of daily_by_pollutant dicts (one per station, in order)
    all_station_data: list[dict[str, dict]] = []
    station_labels: list[str] = []

    for loc_info in TARGET_LOCATIONS:
        loc_id = loc_info["id"]
        label  = loc_info["label"]
        sensors_for_loc = poll_map.get(loc_id, {})

        print(f"\n  Station: {label} (id={loc_id})")
        daily_by_pollutant: dict[str, dict] = {}

        for pname in ["pm25", "pm10", "no2"]:
            sensor_id = sensors_for_loc.get(pname)
            if sensor_id is None:
                print(f"    [{PARAM_DISPLAY[pname]}] No sensor found — skipping.")
                daily_by_pollutant[pname] = {}
                continue

            print(f"    [{PARAM_DISPLAY[pname]}] sensor_id={sensor_id} — fetching ...")
            rows = fetch_hourly(sensor_id, DAYS_BACK, headers)
            print(f"    [{PARAM_DISPLAY[pname]}] Total hourly rows received: {len(rows)}")

            daily_by_pollutant[pname] = hourly_rows_to_daily_means(rows)

        all_station_data.append(daily_by_pollutant)
        station_labels.append(label)

    # ================================================================
    # STEP 3 — Print per-station daily tables
    # ================================================================
    print(f"\n{'='*70}")
    print("STEP 3 — Daily means per station (IST calendar days)")
    print(f"{'='*70}")

    for i, loc_info in enumerate(TARGET_LOCATIONS):
        print_daily_table(
            loc_id=loc_info["id"],
            label=loc_info["label"],
            all_dates=all_dates,
            daily_by_pollutant=all_station_data[i],
        )

    # ================================================================
    # STEP 5 — City average
    # ================================================================
    print_city_average(all_dates, all_station_data, station_labels)

    # ================================================================
    # STEP 6 — Fresh CPCB-ish stations from broad search
    # ================================================================
    print_fresh_cpcb_stations(headers)

    # ================================================================
    # Rate-limit budget
    # ================================================================
    print(f"\n{'='*70}")
    print("Rate-limit headers (from last request):")
    if _base._rate_limit_info:
        for k, v in _base._rate_limit_info.items():
            print(f"  {k}: {v}")
    else:
        print("  (No X-RateLimit-* headers received.)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
