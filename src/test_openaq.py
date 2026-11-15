"""
test_openaq.py  --  Step B: OpenAQ v3 API exploration (read-only, laptop only).

What this script does (in plain English):
  1. Loads the API key safely (env var first, then secrets.toml). Never prints it.
  2. Finds monitoring stations within 25 km of Delhi that measure PM2.5, PM10 or NO2.
  3. Prints a table showing each station's freshness (how old is the latest reading).
  4. For the 3 freshest stations that have all three pollutants, fetches 8 days of
     daily means and prints them in a readable table.
  5. Prints a summary: gaps, missing pollutants, odd values, rate-limit budget.

Run:  python src/test_openaq.py
"""

import os
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict

import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_URL = "https://api.openaq.org/v3"

# Delhi centre coordinates (from CLAUDE.md §4.3)
DELHI_LAT = 28.6139
DELHI_LON = 77.2090
RADIUS_M  = 25_000          # 25 km in metres (API max is 25 000)

# OpenAQ v3 numeric parameter IDs (confirmed from docs.openaq.org)
PARAM_IDS = {
    "PM10":  1,
    "PM2.5": 2,
    "NO2":   7,
}
# Reverse lookup: id -> name
ID_TO_NAME = {v: k for k, v in PARAM_IDS.items()}

IST = ZoneInfo("Asia/Kolkata")
REQUEST_TIMEOUT_S = 15      # seconds (per CLAUDE.md §5.4)
FRESH_HOURS = 24            # a reading is "fresh" if within this many hours


# ---------------------------------------------------------------------------
# 1. API key loading
# ---------------------------------------------------------------------------

def load_api_key() -> str:
    """
    Load the OpenAQ API key without ever printing or logging it.

    Priority:
      1. Environment variable OPENAQ_API_KEY
      2. .streamlit/secrets.toml  (key name: OPENAQ_API_KEY)

    Returns the key string, or exits with a helpful message.
    """
    # Try environment variable first
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if key:
        print("[KEY] Loaded from environment variable OPENAQ_API_KEY.")
        return key

    # Try .streamlit/secrets.toml using stdlib tomllib (Python 3.11+)
    toml_path = os.path.join(
        os.path.dirname(__file__), "..", ".streamlit", "secrets.toml"
    )
    toml_path = os.path.normpath(toml_path)

    if os.path.exists(toml_path):
        try:
            with open(toml_path, "rb") as f:         # tomllib needs binary mode
                secrets = tomllib.load(f)
            key = secrets.get("OPENAQ_API_KEY", "").strip()
            if key:
                print("[KEY] Loaded from .streamlit/secrets.toml.")
                return key
        except Exception as exc:
            print(f"[ERROR] Could not read secrets.toml: {exc}")
    else:
        print(f"[INFO] secrets.toml not found at: {toml_path}")

    print(
        "\n[ERROR] No API key found.\n"
        "  Option A: set environment variable  OPENAQ_API_KEY=<your_key>\n"
        "  Option B: add  OPENAQ_API_KEY = \"<your_key>\"  to .streamlit/secrets.toml\n"
        "  Get a free key at: https://explore.openaq.org/register"
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# 2. HTTP helper
# ---------------------------------------------------------------------------

# We store rate-limit info here so we can print it at the end.
_rate_limit_info: dict = {}


def get(url: str, params: dict, headers: dict) -> dict:
    """
    Make a GET request with error handling for 429 (rate limit) and other errors.

    Returns the parsed JSON dict, or exits with a clear message.
    After each call, saves the rate-limit headers so we can print them later.
    """
    try:
        response = requests.get(
            url, params=params, headers=headers, timeout=REQUEST_TIMEOUT_S
        )

        # Save rate-limit headers (names vary; OpenAQ uses X-RateLimit-*)
        for header in response.headers:
            if "ratelimit" in header.lower():
                _rate_limit_info[header] = response.headers[header]

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After", "unknown")
            print(
                f"\n[ERROR] Rate limit hit (HTTP 429). "
                f"Try again in {retry_after} seconds."
            )
            sys.exit(1)

        if response.status_code == 401:
            print("\n[ERROR] Unauthorised (HTTP 401). Check your API key.")
            sys.exit(1)

        if response.status_code == 422:
            print(f"\n[ERROR] Invalid request (HTTP 422): {response.text}")
            sys.exit(1)

        response.raise_for_status()   # catches any other 4xx / 5xx
        return response.json()

    except requests.exceptions.Timeout:
        print(
            f"\n[ERROR] Request timed out after {REQUEST_TIMEOUT_S} s.\n"
            "Check your internet connection."
        )
        sys.exit(1)
    except requests.exceptions.ConnectionError as exc:
        print(f"\n[ERROR] Connection failed: {exc}")
        sys.exit(1)
    except requests.exceptions.HTTPError as exc:
        print(f"\n[ERROR] HTTP error: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# 3. Find locations near Delhi
# ---------------------------------------------------------------------------

def fetch_locations(headers: dict) -> list[dict]:
    """
    Fetch monitoring locations within 25 km of Delhi that have PM2.5, PM10 or NO2.

    OpenAQ v3 endpoint: GET /v3/locations
      coordinates = "lat,lon"      -- WGS 84, comma-separated
      radius      = metres          -- max 25 000
      parameters_id               -- comma-separated numeric IDs to filter by

    We ask for locations that have ANY of our three pollutants.
    The API filters locations that have at least one sensor matching any of the
    given parameter IDs.

    Returns a list of location dicts from the API's 'results' array.
    """
    # Request up to 200 locations; Delhi has many stations
    all_results = []
    page = 1

    while True:
        data = get(
            url=f"{BASE_URL}/locations",
            params={
                "coordinates": f"{DELHI_LAT},{DELHI_LON}",
                "radius":       RADIUS_M,
                "parameters_id": ",".join(str(i) for i in PARAM_IDS.values()),
                "limit":        100,
                "page":         page,
            },
            headers=headers,
        )
        results = data.get("results", [])
        all_results.extend(results)
        found = data.get("meta", {}).get("found", 0)
        if len(all_results) >= found or not results:
            break
        page += 1

    return all_results


# ---------------------------------------------------------------------------
# Helper: parse which of our three pollutants a location has
# ---------------------------------------------------------------------------

def pollutants_at_location(location: dict) -> dict[str, int]:
    """
    Return a dict of {pollutant_name: sensor_id} for PM2.5, PM10, NO2.

    Each sensor in the API response has a 'parameter' sub-object with 'id'.
    We match against PARAM_IDS.
    """
    found = {}
    for sensor in location.get("sensors", []):
        param_id = sensor.get("parameter", {}).get("id")
        if param_id in ID_TO_NAME:
            name = ID_TO_NAME[param_id]
            # Keep the first sensor found for each pollutant
            if name not in found:
                found[name] = sensor["id"]
    return found


# ---------------------------------------------------------------------------
# Helper: parse the datetimeLast field
# ---------------------------------------------------------------------------

def parse_last_dt(location: dict) -> datetime | None:
    """Parse the datetimeLast.utc string into a timezone-aware datetime."""
    dt_last = location.get("datetimeLast")
    if not dt_last:
        return None
    utc_str = dt_last.get("utc")
    if not utc_str:
        return None
    try:
        # The API returns "2024-09-25T22:00:00Z"; fromisoformat needs "Z" -> "+00:00"
        return datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Helper: hours ago (using Asia/Kolkata "now")
# ---------------------------------------------------------------------------

def hours_ago(dt: datetime | None) -> float | None:
    """Return how many hours ago a UTC datetime was, relative to IST now."""
    if dt is None:
        return None
    now_utc = datetime.now(tz=timezone.utc)
    delta = now_utc - dt
    return round(delta.total_seconds() / 3600, 1)


# ---------------------------------------------------------------------------
# 4. Print location table
# ---------------------------------------------------------------------------

def print_location_table(locations: list[dict]) -> list[dict]:
    """
    Print a table of all matching locations with freshness info.

    Returns a filtered list: only locations that actually have PM2.5 or PM10
    (the API filter uses OR, so a station might only have NO2).
    We keep all three-pollutant stations and also any with PM2.5 or PM10.
    """
    now_ist = datetime.now(tz=IST)
    print(f"\n{'='*72}")
    print(f"OpenAQ v3  --  Locations within 25 km of Delhi  ({now_ist:%Y-%m-%d %H:%M} IST)")
    print(f"{'='*72}")
    print(
        f"{'ID':>8}  {'Name':<28}  {'Provider':<20}  "
        f"{'Pollutants':<18}  {'Last reading':<20}  {'Hours ago':>9}"
    )
    print("-" * 110)

    fresh_count = 0
    kept = []

    for loc in locations:
        poll = pollutants_at_location(loc)
        # Only keep locations with PM2.5 or PM10 (they're needed for CPCB AQI)
        if not ({"PM2.5", "PM10"} & set(poll)):
            continue

        last_dt = parse_last_dt(loc)
        h_ago   = hours_ago(last_dt)
        last_str = last_dt.strftime("%Y-%m-%d %H:%M UTC") if last_dt else "unknown"
        h_str    = f"{h_ago:.1f} h" if h_ago is not None else "unknown"
        fresh    = h_ago is not None and h_ago <= FRESH_HOURS

        if fresh:
            fresh_count += 1

        poll_str = "+".join(sorted(poll.keys()))   # e.g. "NO2+PM10+PM2.5"
        provider = loc.get("provider", {}).get("name", "unknown")

        # License / attribution
        licenses = loc.get("licenses") or []
        for lic in licenses:
            attr = lic.get("attribution") or {}
            attr_name = attr.get("name", "")
            lic_name  = lic.get("name", "")
            if attr_name or lic_name:
                # Print below the row; collected here, printed after table
                loc["_license_str"] = f"{lic_name} / {attr_name}".strip(" /")
                break
        else:
            loc["_license_str"] = ""

        freshness_flag = "  <-- FRESH" if fresh else ""
        print(
            f"{loc['id']:>8}  {loc.get('name','')[:28]:<28}  "
            f"{provider[:20]:<20}  {poll_str:<18}  {last_str:<20}  "
            f"{h_str:>9}{freshness_flag}"
        )

        # Save for later steps
        loc["_poll_sensors"] = poll
        loc["_hours_ago"]    = h_ago
        kept.append(loc)

    print("-" * 110)
    print(f"Total matching locations (PM2.5 or PM10): {len(kept)}")
    print(f"Locations with a reading in the last {FRESH_HOURS} h: {fresh_count}")

    # Print unique license strings
    seen_lic = set()
    for loc in kept:
        ls = loc.get("_license_str", "")
        if ls and ls not in seen_lic:
            print(f"[LICENSE] {ls}")
            seen_lic.add(ls)

    return kept


# ---------------------------------------------------------------------------
# 5. Fetch 8-day daily means for top-3 all-pollutant locations
# ---------------------------------------------------------------------------

def fetch_daily_means(
    loc: dict, sensor_id: int, pollutant_name: str,
    datetime_from: str, datetime_to: str, headers: dict
) -> dict[str, float | None]:
    """
    Fetch daily aggregated measurements for one sensor over the last 8 days.

    OpenAQ v3 endpoint:  GET /v3/sensors/{sensor_id}/days
      datetime_from  -- ISO-8601 date string, e.g. "2024-11-07"
      datetime_to    -- ISO-8601 date string, e.g. "2024-11-15"
      limit          -- max rows to return

    The endpoint returns pre-computed daily means (computed from hourly means,
    01:00 to 00:00 local time per OpenAQ docs).

    Returns a dict of {date_str: value_or_None}.
    """
    data = get(
        url=f"{BASE_URL}/sensors/{sensor_id}/days",
        params={
            "datetime_from": datetime_from,
            "datetime_to":   datetime_to,
            "limit":         20,            # 8 days max, 20 is plenty
        },
        headers=headers,
    )

    daily: dict[str, float | None] = {}
    for row in data.get("results", []):
        # 'period' has 'datetimeFrom' and 'datetimeTo'; we use datetimeFrom as the date label
        period = row.get("period", {})
        dt_from = period.get("datetimeFrom", {})
        date_str = None

        # Try local date first, fall back to UTC
        local_str = dt_from.get("local") or dt_from.get("utc")
        if local_str:
            try:
                date_str = local_str[:10]   # keep "YYYY-MM-DD" portion
            except Exception:
                pass

        value = row.get("value")
        if date_str:
            daily[date_str] = round(float(value), 2) if value is not None else None

    return daily


def print_measurements_table(locations_top3: list[dict], headers: dict) -> None:
    """
    For the top 3 all-pollutant stations, fetch and print 8-day daily means.

    We use /v3/sensors/{sensor_id}/days which returns pre-aggregated daily means.
    One request per pollutant per station = max 9 requests total.
    """
    now_utc = datetime.now(tz=timezone.utc)
    # Last 8 complete days + today
    dt_from = (now_utc - timedelta(days=8)).strftime("%Y-%m-%d")
    dt_to   = now_utc.strftime("%Y-%m-%d")

    print(f"\n{'='*72}")
    print("Daily means for the top-3 all-pollutant stations (last 8 days)")
    print(f"Period: {dt_from}  to  {dt_to}  (UTC dates)")
    print(f"Units: PM2.5 and PM10 in µg/m³,  NO2 in µg/m³")
    print(f"{'='*72}")

    # Build a list of all expected dates for gap detection
    all_dates = [
        (now_utc - timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(8, -1, -1)
    ]

    summary_gaps: dict[str, list[str]] = {}  # location name -> list of gap dates

    for loc in locations_top3:
        loc_name = loc.get("name", f"id={loc['id']}")
        poll_sensors = loc["_poll_sensors"]   # {pollutant_name: sensor_id}

        print(f"\nStation: {loc_name}  (id={loc['id']}, provider={loc.get('provider',{}).get('name','')})")
        print(f"{'Date':<12}  {'PM2.5 µg/m³':>14}  {'PM10 µg/m³':>12}  {'NO2 µg/m³':>12}")
        print("-" * 55)

        # Fetch daily data for each pollutant
        poll_data: dict[str, dict] = {}
        for pname in ["PM2.5", "PM10", "NO2"]:
            sid = poll_sensors.get(pname)
            if sid:
                poll_data[pname] = fetch_daily_means(
                    loc, sid, pname, dt_from, dt_to, headers
                )
            else:
                poll_data[pname] = {}

        # Print one row per date
        gap_dates = []
        for date_str in all_dates:
            pm25 = poll_data["PM2.5"].get(date_str)
            pm10 = poll_data["PM10"].get(date_str)
            no2  = poll_data["NO2"].get(date_str)

            pm25_str = f"{pm25:>14.1f}" if pm25 is not None else f"{'---':>14}"
            pm10_str = f"{pm10:>12.1f}" if pm10 is not None else f"{'---':>12}"
            no2_str  = f"{no2:>12.1f}"  if no2  is not None else f"{'---':>12}"

            # Flag odd values: PM2.5 or PM10 above 1000 µg/m³ is implausible
            flags = []
            if pm25 is not None and pm25 > 1000:
                flags.append("PM2.5 very high?")
            if pm10 is not None and pm10 > 1000:
                flags.append("PM10 very high?")
            if no2 is not None and no2 > 500:
                flags.append("NO2 very high?")

            has_any_data = any(v is not None for v in [pm25, pm10, no2])
            if not has_any_data:
                gap_dates.append(date_str)

            flag_str = "  WARN: " + ", ".join(flags) if flags else ""
            print(f"{date_str:<12}  {pm25_str}  {pm10_str}  {no2_str}{flag_str}")

        summary_gaps[loc_name] = gap_dates

    return summary_gaps


# ---------------------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------------------

def print_summary(locations: list[dict], summary_gaps: dict) -> None:
    """Print a plain-English summary of what we found."""
    fresh = [loc for loc in locations if (loc.get("_hours_ago") or 999) <= FRESH_HOURS]
    all3  = [
        loc for loc in fresh
        if {"PM2.5", "PM10", "NO2"} <= set(loc.get("_poll_sensors", {}).keys())
    ]

    print(f"\n{'='*72}")
    print("SUMMARY")
    print(f"{'='*72}")
    print(f"Fresh stations (reading within {FRESH_HOURS} h):  {len(fresh)}")
    print(f"Fresh stations with PM2.5 + PM10 + NO2:   {len(all3)}")

    if summary_gaps:
        for loc_name, gap_dates in summary_gaps.items():
            if gap_dates:
                print(f"[GAPS] {loc_name}: missing data on {gap_dates}")
            else:
                print(f"[OK]   {loc_name}: no gaps in last 8 days")

    # Anything unexpected?
    notes = []
    if len(fresh) == 0:
        notes.append(
            "No fresh data found. OpenAQ may not have live Delhi feeds right now. "
            "Open-Meteo (which we already use) will remain the live data source."
        )
    if len(all3) == 0 and len(fresh) > 0:
        notes.append(
            "No single station has all three of PM2.5, PM10 and NO2 fresh. "
            "If we use OpenAQ we would need to combine stations, which adds complexity."
        )
    if len(all3) >= 1:
        notes.append(
            "OpenAQ has fresh all-pollutant data. This could be a cross-check source, "
            "but remember: OpenAQ values are real sensor readings, while Open-Meteo "
            "values are model estimates. They will differ."
        )

    for note in notes:
        print(f"\n[NOTE] {note}")

    # Rate-limit budget
    print(f"\n{'='*72}")
    print("Rate-limit headers from the last request:")
    if _rate_limit_info:
        for k, v in _rate_limit_info.items():
            print(f"  {k}: {v}")
    else:
        print("  (No X-RateLimit-* headers received -- check API plan.)")
    print(f"{'='*72}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Orchestrate all steps.

    Steps:
      1. Load API key safely.
      2. Find locations near Delhi.
      3. Print location table (freshness, pollutants, license).
      4. For top-3 all-pollutant fresh stations, print 8-day daily means.
      5. Print summary.
    """
    # Step 1: key
    api_key = load_api_key()
    headers = {"X-API-Key": api_key}   # Send key as header, never in the URL

    # Step 2: locations
    print("\n[STEP 2] Fetching locations within 25 km of Delhi ...")
    locations_raw = fetch_locations(headers)
    print(f"         API returned {len(locations_raw)} raw location records.")

    # Step 3: print table, filter to PM2.5/PM10 stations
    locations = print_location_table(locations_raw)

    if not locations:
        print("\n[INFO] No matching locations found. Nothing more to do.")
        return

    # Step 4: pick top-3 all-pollutant fresh stations (sorted by freshness)
    all3_fresh = [
        loc for loc in locations
        if {"PM2.5", "PM10", "NO2"} <= set(loc.get("_poll_sensors", {}).keys())
        and (loc.get("_hours_ago") or 999) <= FRESH_HOURS
    ]
    all3_fresh.sort(key=lambda x: x.get("_hours_ago") or 999)
    top3 = all3_fresh[:3]

    summary_gaps = {}

    if not top3:
        print(
            "\n[INFO] No station with fresh data has all three of PM2.5, PM10 and NO2.\n"
            "       Skipping measurement table. See summary below."
        )
        # Still try the freshest stations that have at least PM2.5 + PM10
        pm25_pm10_fresh = [
            loc for loc in locations
            if {"PM2.5", "PM10"} <= set(loc.get("_poll_sensors", {}).keys())
            and (loc.get("_hours_ago") or 999) <= FRESH_HOURS
        ]
        pm25_pm10_fresh.sort(key=lambda x: x.get("_hours_ago") or 999)
        if pm25_pm10_fresh:
            print(
                f"[INFO] Showing measurements for best PM2.5+PM10 station instead: "
                f"{pm25_pm10_fresh[0].get('name')}"
            )
            summary_gaps = print_measurements_table(pm25_pm10_fresh[:1], headers)
    else:
        print(
            f"\n[STEP 4] Fetching 8-day daily means for top {len(top3)} stations "
            f"(1 request per pollutant per station = max {len(top3)*3} requests) ..."
        )
        summary_gaps = print_measurements_table(top3, headers)

    # Step 5: summary
    print_summary(locations, summary_gaps)


if __name__ == "__main__":
    main()
