"""
discover_stations.py  --  Step D: Station discovery for Delhi (read-only, laptop only).

What this script does (in plain English):
  1. Finds candidate stations within 25 km of Delhi centre (28.6139, 77.2090).
     Filters: name contains "Delhi", provider is CPCB or N/A, last reading < 6 h old.
     Excludes: AirGradient, AirNow, caaqm, Noida, Ghaziabad, Faridabad, Gurugram.
  2. For each candidate station, calls GET /v3/locations/{id}/sensors with 1.2s delay
     between calls (pacing < 60 req/min) and retries on HTTP 429.
  3. Picks the freshest sensor (< 6 h) for each of PM2.5, PM10, and NO2.
     (Note: new NO2 sensors report in ppb, param id 15).
  4. Keeps only stations having fresh sensors for all three pollutants.
  5. Selects up to 10 stations spread across the city using Farthest-Point Sampling (FPS),
     starting from the station closest to Connaught Place / Delhi centre.
  6. Saves chosen stations to data/delhi_stations.json (contains no secrets).
  7. Prints total API requests used and rate-limit headers.

Run:  python src/discover_stations.py
"""

import os
import sys
import time
import math
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Any

import numpy as np
import requests
from sklearn.cluster import KMeans

# ---------------------------------------------------------------------------
# Reuse helpers and constants from src/test_openaq.py
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
import test_openaq as _base  # noqa: E402

load_api_key = _base.load_api_key
parse_last_dt = _base.parse_last_dt
hours_ago = _base.hours_ago
BASE_URL = _base.BASE_URL
DELHI_LAT = _base.DELHI_LAT  # 28.6139
DELHI_LON = _base.DELHI_LON  # 77.2090
RADIUS_M = _base.RADIUS_M    # 25_000
IST = _base.IST
REQUEST_TIMEOUT_S = _base.REQUEST_TIMEOUT_S

# ---------------------------------------------------------------------------
# Discovery criteria constants
# ---------------------------------------------------------------------------
MAX_STALE_HOURS = 6.0        # Sensor reading must be strictly under 6 hours old
PACE_DELAY_S = 1.2           # Pacing to stay well under 60 requests/minute
MAX_CHOSEN_STATIONS = 12     # 12 clusters across the city

# Output path
OUTPUT_FILE = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "data", "delhi_stations.json")
)

# Well-known Delhi stations to check
WELL_KNOWN_STATIONS = [
    "Anand Vihar",
    "ITO",
    "R K Puram",
    "Punjabi Bagh",
    "Wazirpur",
    "Rohini",
    "Jahangirpuri",
]

# Providers and names to exclude
EXCLUDE_TERMS = [
    "airgradient",
    "airnow",
    "caaqm",
    "noida",
    "ghaziabad",
    "faridabad",
    "gurugram",
]

# Track request count and rate limits
request_count = 0
_rate_limit_info: dict[str, str] = {}


# ---------------------------------------------------------------------------
# Paced GET helper with 429 retry
# ---------------------------------------------------------------------------

def paced_get(url: str, params: dict, headers: dict) -> dict:
    """
    Make a GET request with timeout, rate-limit header tracking,
    and automatic retry on HTTP 429.
    """
    global request_count, _rate_limit_info

    for attempt in range(2):  # 1 try + 1 retry
        request_count += 1
        resp = requests.get(
            url, params=params, headers=headers, timeout=REQUEST_TIMEOUT_S
        )

        # Store rate-limit headers
        for h in resp.headers:
            if "ratelimit" in h.lower():
                _rate_limit_info[h] = resp.headers[h]

        if resp.status_code == 429:
            retry_after_str = resp.headers.get("Retry-After", "5")
            try:
                retry_wait = max(int(retry_after_str), 2)
            except ValueError:
                retry_wait = 5

            if attempt == 0:
                print(f"    [RATE LIMIT 429] Backing off for {retry_wait}s before retrying...")
                time.sleep(retry_wait)
                continue
            else:
                print(f"    [ERROR] HTTP 429 on retry after waiting {retry_wait}s.")
                resp.raise_for_status()

        if resp.status_code == 401:
            print("\n[ERROR] Unauthorised (HTTP 401). Check your API key.")
            sys.exit(1)

        resp.raise_for_status()
        return resp.json()

    return {}


def fetch_sensors_safe(loc_id: int, headers: dict) -> tuple[list[dict] | None, str | None]:
    """
    Fetch sensors for one location.
    Retries once after 3 seconds on HTTP 5xx, network error, or timeout.
    Returns (sensors_list, None) on success, or (None, error_reason) on failure.
    """
    for attempt in range(2):
        try:
            data = paced_get(
                url=f"{BASE_URL}/locations/{loc_id}/sensors",
                params={"limit": 100},
                headers=headers,
            )
            return data.get("results", []), None
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else 0
            reason = f"HTTP {status_code}"
            if status_code >= 500 and attempt == 0:
                print(f" (HTTP {status_code}, retrying in 3s...)", end="", flush=True)
                time.sleep(3)
                continue
            return None, reason
        except requests.exceptions.Timeout:
            if attempt == 0:
                print(" (timeout, retrying in 3s...)", end="", flush=True)
                time.sleep(3)
                continue
            return None, "Request timed out"
        except requests.exceptions.ConnectionError:
            if attempt == 0:
                print(" (connection error, retrying in 3s...)", end="", flush=True)
                time.sleep(3)
                continue
            return None, "Network connection error"
        except requests.exceptions.RequestException as exc:
            return None, str(exc)
        except Exception as exc:
            return None, str(exc)

    return None, "Max retries exceeded"


# ---------------------------------------------------------------------------
# Step 1: Find candidate locations within 25 km of Delhi
# ---------------------------------------------------------------------------

def is_provider_cpcb_or_na(provider_name: str) -> bool:
    """Return True if provider is CPCB, DPCC, empty, or N/A."""
    p = provider_name.lower().strip()
    if not p or p in ["n/a", "none", "unknown", "null"]:
        return True
    if "cpcb" in p or "central pollution control board" in p or "dpcc" in p:
        return True
    return False


def is_excluded(name: str, provider_name: str) -> bool:
    """Return True if name or provider contains any excluded keyword."""
    combined = f"{name} {provider_name}".lower()
    return any(excl in combined for excl in EXCLUDE_TERMS)


def find_candidate_locations(headers: dict) -> list[dict]:
    """
    Fetch locations within 25 km of Delhi and filter down to fresh CPCB/Delhi candidates.
    """
    print(f"\n[STEP 1] Fetching locations within 25 km of Delhi ({DELHI_LAT}, {DELHI_LON}) ...")

    all_locations = []
    page = 1

    try:
        while True:
            data = paced_get(
                url=f"{BASE_URL}/locations",
                params={
                    "coordinates": f"{DELHI_LAT},{DELHI_LON}",
                    "radius": RADIUS_M,
                    # PM10=1, PM2.5=2, NO2=7 (ug/m3) or 15 (ppb)
                    "parameters_id": "1,2,7,15",
                    "limit": 100,
                    "page": page,
                },
                headers=headers,
            )
            results = data.get("results", [])
            all_locations.extend(results)
            found = data.get("meta", {}).get("found", 0)
            if len(all_locations) >= found or not results:
                break
            page += 1
            time.sleep(0.5)
    except requests.exceptions.RequestException as exc:
        print(f"\n[ERROR] Network error while fetching candidate locations: {exc}")
        return []

    print(f"         Total raw locations returned by API: {len(all_locations)}")

    candidates = []
    for loc in all_locations:
        name = loc.get("name") or ""
        provider_name = (loc.get("provider") or {}).get("name") or ""

        # Must contain "Delhi"
        if "delhi" not in name.lower():
            continue

        # Must not have excluded keywords
        if is_excluded(name, provider_name):
            continue

        # Provider must be CPCB or N/A
        if not is_provider_cpcb_or_na(provider_name):
            continue

        # Must have valid coordinates
        coords = loc.get("coordinates") or {}
        lat = coords.get("latitude")
        lon = coords.get("longitude")
        if lat is None or lon is None:
            continue

        # Overall station reading must be fresh (< 6 hours)
        last_dt = parse_last_dt(loc)
        h_ago = hours_ago(last_dt)
        if h_ago is None or h_ago > MAX_STALE_HOURS:
            continue

        loc["_hours_ago"] = h_ago
        loc["_lat"] = float(lat)
        loc["_lon"] = float(lon)
        candidates.append(loc)

    print(f"         Filtered candidate stations (< {MAX_STALE_HOURS}h, CPCB/Delhi): {len(candidates)}")
    return candidates


# ---------------------------------------------------------------------------
# Step 2 & 3: Inspect sensors per candidate and pick best fresh sensor
# ---------------------------------------------------------------------------

def inspect_and_filter_sensors(candidates: list[dict], headers: dict) -> tuple[list[dict], int]:
    """
    For each candidate station:
      - Call GET /v3/locations/{id}/sensors with 1.2s delay
      - Handle HTTP 5xx, network errors, and timeouts with 3s wait and 1 retry
      - Pick the sensor with the most recent datetimeLast for PM2.5, PM10, and NO2
      - Keep only if ALL THREE pollutants have a sensor with datetimeLast < 6h old
    """
    print(f"\n[STEP 2 & 3] Querying sensors for {len(candidates)} candidate stations...")
    print(f"             (Paced at {PACE_DELAY_S}s delay to stay under 60 req/min)\n")

    valid_stations = []
    error_skip_count = 0

    for idx, loc in enumerate(candidates, start=1):
        loc_id = loc["id"]
        loc_name = loc.get("name", "Unknown")

        print(f"  [{idx:02d}/{len(candidates):02d}] Location {loc_id}: {loc_name[:38]:<38}", end="", flush=True)

        # Rate-limiting delay between sensor calls
        time.sleep(PACE_DELAY_S)

        sensors, err_reason = fetch_sensors_safe(loc_id, headers)
        if sensors is None:
            print(f" -> [SKIP] Location {loc_id} {loc_name}: {err_reason}")
            error_skip_count += 1
            continue

        # Categorise sensors by pollutant
        pollutant_candidates: dict[str, list[dict]] = {
            "pm25": [],
            "pm10": [],
            "no2": [],
        }

        for s in sensors:
            param = s.get("parameter") or {}
            pname = (param.get("name") or "").lower().strip()
            pid = param.get("id")

            # Parse sensor's last reading timestamp
            dt_last = (s.get("datetimeLast") or {}).get("utc")
            if not dt_last:
                continue

            try:
                dt_obj = datetime.fromisoformat(dt_last.replace("Z", "+00:00"))
            except ValueError:
                continue

            now_utc = datetime.now(tz=timezone.utc)
            s_hours_ago = (now_utc - dt_obj).total_seconds() / 3600.0

            sensor_record = {
                "id": s.get("id"),
                "param_id": pid,
                "param_name": pname,
                "units": param.get("units") or "unknown",
                "dt_last": dt_obj,
                "hours_ago": round(s_hours_ago, 2),
            }

            if pname in ["pm25", "pm2.5"] or pid == 2:
                pollutant_candidates["pm25"].append(sensor_record)
            elif pname == "pm10" or pid == 1:
                pollutant_candidates["pm10"].append(sensor_record)
            elif pname == "no2" or pid in [7, 15]:
                pollutant_candidates["no2"].append(sensor_record)

        # For each pollutant, pick the one with most recent reading (smallest hours_ago)
        chosen_sensors: dict[str, dict] = {}
        all_three_fresh = True

        for p_key in ["pm25", "pm10", "no2"]:
            candidates_for_p = pollutant_candidates[p_key]
            if not candidates_for_p:
                all_three_fresh = False
                break

            # Sort by dt_last descending (most recent first)
            candidates_for_p.sort(key=lambda x: x["dt_last"], reverse=True)
            freshest = candidates_for_p[0]

            if freshest["hours_ago"] <= MAX_STALE_HOURS:
                chosen_sensors[p_key] = freshest
            else:
                all_three_fresh = False
                break

        if all_three_fresh:
            print(" -> [OK] All 3 fresh")
            loc["_chosen_sensors"] = chosen_sensors
            valid_stations.append(loc)
        else:
            missing = [k for k in ["pm25", "pm10", "no2"] if k not in chosen_sensors]
            print(f" -> [SKIP] Missing fresh: {', '.join(missing)}")

    print(f"\nStations skipped due to errors: {error_skip_count}")
    print(f"Stations with fresh PM2.5 + PM10 + NO2 (< {MAX_STALE_HOURS}h): {len(valid_stations)}")
    return valid_stations, error_skip_count


def print_valid_stations_table(stations: list[dict]) -> None:
    """Print a clean summary table of valid stations and their chosen sensors."""
    print(f"\n{'='*115}")
    print(f"VALID STATIONS SUMMARY (Fresh PM2.5, PM10 and NO2 within {MAX_STALE_HOURS}h)")
    print(f"{'='*115}")
    print(
        f"{'ID':>6}  {'Station Name':<32}  {'Lat':>8}  {'Lon':>8}  "
        f"{'PM2.5 Sensor (unit, h)':<22}  {'PM10 Sensor (unit, h)':<22}  {'NO2 Sensor (unit, h)':<22}"
    )
    print("-" * 135)

    for st in stations:
        s = st["_chosen_sensors"]
        pm25_str = f"{s['pm25']['id']} ({s['pm25']['units']}, {s['pm25']['hours_ago']:.1f}h)"
        pm10_str = f"{s['pm10']['id']} ({s['pm10']['units']}, {s['pm10']['hours_ago']:.1f}h)"
        no2_str = f"{s['no2']['id']} ({s['no2']['units']}, {s['no2']['hours_ago']:.1f}h)"

        print(
            f"{st['id']:>6}  {st.get('name', '')[:32]:<32}  "
            f"{st['_lat']:>8.4f}  {st['_lon']:>8.4f}  "
            f"{pm25_str:<22}  {pm10_str:<22}  {no2_str:<22}"
        )
    print("-" * 135)


# ---------------------------------------------------------------------------
# Step 4: Spatial Selection via K-Means Clustering
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great circle distance between two points in kilometres."""
    R = 6371.0  # Earth's radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def select_stations_kmeans(stations: list[dict], n_clusters: int = MAX_CHOSEN_STATIONS) -> list[dict]:
    """
    Select stations using KMeans clustering on [lat, lon]:
      1. Fit KMeans(n_clusters=12, random_state=42, n_init=10) on [lat, lon].
      2. For each cluster, pick the station closest to the cluster centre.
      3. Track cluster_size and calculate distance to Delhi centre.
    """
    if not stations:
        return []

    # Calculate distance to centre for all stations
    for st in stations:
        st["_dist_centre_km"] = haversine_km(st["_lat"], st["_lon"], DELHI_LAT, DELHI_LON)

    k = min(n_clusters, len(stations))
    coords = np.array([[st["_lat"], st["_lon"]] for st in stations])

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(coords)
    centers = kmeans.cluster_centers_

    # Group stations by cluster
    clusters: dict[int, list[dict]] = {i: [] for i in range(k)}
    for st, label in zip(stations, labels):
        st["_cluster_id"] = int(label)
        clusters[int(label)].append(st)

    chosen = []
    for c_id in range(k):
        members = clusters[c_id]
        c_lat, c_lon = centers[c_id]
        cluster_size = len(members)

        # Pick station closest to cluster centre
        best_station = min(
            members,
            key=lambda s: haversine_km(s["_lat"], s["_lon"], c_lat, c_lon)
        )
        best_station["cluster_id"] = c_id + 1  # 1-indexed for display
        best_station["cluster_size"] = cluster_size
        chosen.append(best_station)

    return chosen


def print_kmeans_clusters(chosen: list[dict], all_valid_stations: list[dict]) -> None:
    """
    Print a 12-row table for each cluster:
      cluster number, number of stations, chosen station id, name, lat, lon, dist to centre.
    Also check which well-known stations were valid but NOT chosen.
    """
    print(f"\n{'='*95}")
    print(f"STEP 4: K-MEANS SELECTION ({len(chosen)} CLUSTERS)")
    print(f"{'='*95}")
    print(
        f"{'Cluster':>7}  {'Size':>4}  {'ID':>6}  {'Station Name':<35}  {'Lat':>8}  {'Lon':>8}  {'Dist Centre':>12}"
    )
    print("-" * 95)

    for st in chosen:
        print(
            f"{st['cluster_id']:>7}  {st['cluster_size']:>4}  {st['id']:>6}  "
            f"{st.get('name', '')[:35]:<35}  {st['_lat']:>8.4f}  {st['_lon']:>8.4f}  "
            f"{st['_dist_centre_km']:>10.2f} km"
        )
    print("-" * 95)

    # Check well-known stations
    chosen_ids = {st["id"] for st in chosen}
    print(f"\n{'='*95}")
    print("WELL-KNOWN STATIONS STATUS")
    print(f"{'='*95}")

    valid_not_chosen = []
    for wk in WELL_KNOWN_STATIONS:
        # Check if any station in all_valid_stations matches wk (case-insensitive)
        matched_valid = [
            st for st in all_valid_stations
            if wk.lower() in st.get("name", "").lower()
        ]
        if not matched_valid:
            print(f"  - {wk:<16}: NOT in valid stations (offline, missing sensor, or filtered)")
        else:
            for st in matched_valid:
                if st["id"] in chosen_ids:
                    print(f"  - {wk:<16} (ID {st['id']}): CHOSEN in Cluster {st.get('cluster_id')}")
                else:
                    c_num = st.get("_cluster_id", -1) + 1
                    winner = next((c for c in chosen if c["cluster_id"] == c_num), None)
                    winner_name = winner.get("name", "Unknown") if winner else "Unknown"
                    print(
                        f"  - {wk:<16} (ID {st['id']}): VALID but NOT CHOSEN "
                        f"(Cluster {c_num} selected {winner_name})"
                    )
                    valid_not_chosen.append((wk, st["id"], st.get("name", ""), c_num))

    print("-" * 95)
    if valid_not_chosen:
        print(f"Total well-known stations valid but not chosen: {len(valid_not_chosen)}")
        for wk, sid, sname, c_num in valid_not_chosen:
            print(f"    * {wk} (ID {sid}, {sname}) in Cluster {c_num}")
    else:
        print("All valid well-known stations were chosen!")


# ---------------------------------------------------------------------------
# Step 5: Save to data/delhi_stations.json
# ---------------------------------------------------------------------------

def save_stations_to_json(chosen: list[dict], filepath: str) -> None:
    """Save the chosen stations to a clean JSON file (contains no secrets)."""
    now_ist = datetime.now(tz=IST).isoformat()

    station_records = []
    for st in chosen:
        sensors_dict = st["_chosen_sensors"]
        record = {
            "id": st["id"],
            "name": st.get("name", ""),
            "latitude": round(st["_lat"], 5),
            "longitude": round(st["_lon"], 5),
            "distance_from_centre_km": round(st["_dist_centre_km"], 2),
            "cluster_size": st.get("cluster_size", 1),
            "sensors": {
                "pm25": {
                    "sensor_id": sensors_dict["pm25"]["id"],
                    "units": sensors_dict["pm25"]["units"],
                },
                "pm10": {
                    "sensor_id": sensors_dict["pm10"]["id"],
                    "units": sensors_dict["pm10"]["units"],
                },
                "no2": {
                    "sensor_id": sensors_dict["no2"]["id"],
                    "units": sensors_dict["no2"]["units"],
                },
            },
        }
        station_records.append(record)

    output_payload = {
        "created_at": now_ist,
        "centre_coordinates": {
            "latitude": DELHI_LAT,
            "longitude": DELHI_LON,
        },
        "station_count": len(station_records),
        "stations": station_records,
    }

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\n[STEP 5] Saved {len(station_records)} stations to: {filepath}")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("OpenAQ v3  --  Delhi Monitoring Station Discovery (Step D)")
    print("=" * 80)

    # Key loading (never printed)
    api_key = load_api_key()
    headers = {"X-API-Key": api_key}

    # 1. Candidate locations
    candidates = find_candidate_locations(headers)
    if not candidates:
        print("[WARN] No candidate stations found meeting initial criteria. Stopping.")
        return

    # 2 & 3. Sensors query and validation
    valid_stations, error_skip_count = inspect_and_filter_sensors(candidates, headers)
    if not valid_stations:
        print("[WARN] No stations had all three fresh sensors (PM2.5, PM10, NO2 < 6h). Stopping.")
        if error_skip_count > 0:
            print(f"Stations skipped due to errors: {error_skip_count}")
        return

    print_valid_stations_table(valid_stations)

    # 4. Spatial selection (K-Means Clustering)
    chosen = select_stations_kmeans(valid_stations, n_clusters=MAX_CHOSEN_STATIONS)
    print_kmeans_clusters(chosen, valid_stations)

    # 5. Save to JSON
    save_stations_to_json(chosen, OUTPUT_FILE)

    # 6. Request & rate-limit summary
    print(f"\n{'='*80}")
    print("EXECUTION SUMMARY & RATE-LIMIT STATUS")
    print(f"{'='*80}")
    print(f"Total API requests made: {request_count}")
    print(f"Stations skipped due to errors: {error_skip_count}")
    if _rate_limit_info:
        for k, v in _rate_limit_info.items():
            print(f"  {k}: {v}")
    else:
        print("  (No X-RateLimit-* headers received)")
    print("=" * 80)


if __name__ == "__main__":
    main()
