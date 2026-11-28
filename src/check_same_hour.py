"""
Diagnostic script (read-only): inspect all sensors on OpenAQ location 5613 (ITO)
and compare current PM10 and NO2 sensors at the exact CPCB reference timestamp.

Never prints the API key.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# Add project root to sys.path so sibling src/ modules can be imported directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_fetch_openaq import BASE_URL, NO2_PPB_TO_UGM3, REQUEST_TIMEOUT_S, load_api_key

KOLKATA_TZ = ZoneInfo("Asia/Kolkata")
LOCATION_ID = 5613  # ITO, Delhi

# Reference from user's uploaded CPCBCCR screenshot (Delhi, Updated 13:30 local time)
REF_TIMESTAMP_IST = datetime(2026, 11, 28, 13, 30, tzinfo=KOLKATA_TZ)
CPCB_REF = {
    "pm25": 106.0,
    "pm10": 109.0,
    "no2":  15.0,
}


def parse_kolkata_dt(dt_obj: dict | str | None) -> datetime | None:
    """Parse an OpenAQ datetime dict (local/utc) or ISO string into Asia/Kolkata."""
    if not dt_obj:
        return None
    if isinstance(dt_obj, str):
        try:
            dt = datetime.fromisoformat(dt_obj.replace("Z", "+00:00"))
            return dt.replace(tzinfo=KOLKATA_TZ) if dt.tzinfo is None else dt.astimezone(KOLKATA_TZ)
        except Exception:
            return None
    local_str = dt_obj.get("local")
    utc_str = dt_obj.get("utc")
    if local_str:
        try:
            dt = datetime.fromisoformat(local_str)
            return dt.replace(tzinfo=KOLKATA_TZ) if dt.tzinfo is None else dt.astimezone(KOLKATA_TZ)
        except Exception:
            pass
    if utc_str:
        try:
            return datetime.fromisoformat(utc_str.replace("Z", "+00:00")).astimezone(KOLKATA_TZ)
        except Exception:
            pass
    return None


def fetch_location_sensors(location_id: int, api_key: str) -> list[dict]:
    """Fetch all sensors for a location via GET /v3/locations/{id}/sensors."""
    url = f"{BASE_URL}/locations/{location_id}/sensors"
    headers = {"X-API-Key": api_key}
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
    return resp.json().get("results", [])


def fetch_sensor_hours(sensor_id: int, api_key: str, dt_from: datetime, dt_to: datetime) -> list[tuple[datetime, float, str]]:
    """Fetch hourly readings for a sensor between dt_from and dt_to."""
    url = f"{BASE_URL}/sensors/{sensor_id}/hours"
    params = {
        "datetime_from": dt_from.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datetime_to": dt_to.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": 1000,
    }
    headers = {"X-API-Key": api_key}
    resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()

    rows = []
    for item in resp.json().get("results", []):
        val = item.get("value")
        if val is None:
            continue
        try:
            val = float(val)
        except (ValueError, TypeError):
            continue
        dt_kol = parse_kolkata_dt(item.get("period", {}).get("datetimeFrom"))
        if dt_kol is None:
            continue
        units = (item.get("parameter") or {}).get("units") or ""
        rows.append((dt_kol, val, units))

    rows.sort(key=lambda r: r[0])
    return rows


def main() -> None:
    api_key = load_api_key()
    now_kol = datetime.now(KOLKATA_TZ)

    print("=" * 90)
    print("SAME-TIMESTAMP DIAGNOSTIC: OpenAQ Location 5613 (ITO) vs CPCB Reference")
    print(f"CPCB Reference : {REF_TIMESTAMP_IST.strftime('%Y-%m-%d %H:%M %Z')} | "
          f"PM2.5={CPCB_REF['pm25']} | PM10={CPCB_REF['pm10']} | NO2={CPCB_REF['no2']} ug/m3")
    print(f"Script Run Time: {now_kol.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("=" * 90)

    # 1. List every sensor on location 5613
    sensors = fetch_location_sensors(LOCATION_ID, api_key)
    print(f"\nAll sensors on location {LOCATION_ID} ({len(sensors)} total):")
    print(f"  {'ID':>8} | {'Param':<8} | {'Units':<10} | {'Last Reading (IST)':<22} | {'Current?':<8} | Mark")
    print("  " + "-" * 84)

    target_sensors = []
    for s in sensors:
        sid = s.get("id")
        param_info = s.get("parameter") or {}
        p_name = str(param_info.get("name", "unknown")).lower()
        p_units = str(param_info.get("units", "unknown"))
        latest_obj = s.get("latest") or {}
        last_dt = parse_kolkata_dt(latest_obj.get("datetime"))
        last_str = last_dt.strftime("%Y-%m-%d %H:%M %Z") if last_dt else "None"
        is_current = bool(last_dt and (now_kol - last_dt) <= timedelta(hours=24))

        mark = ""
        if p_name == "no2":
            if "ppb" in p_units.lower():
                mark = "[NO2 - ppb]"
            else:
                mark = "[NO2 - mass ug/m3]"
        elif p_name == "pm10":
            mark = "[PM10]"

        print(
            f"  {str(sid):>8} | {p_name:<8} | {p_units:<10} | {last_str:<22} | "
            f"{('YES' if is_current else 'NO'):<8} | {mark}"
        )

        if is_current and p_name in ("no2", "pm10"):
            target_sensors.append({
                "id": sid,
                "param": p_name,
                "units": p_units,
                "last_dt": last_dt,
            })

    # 2. Fetch hourly values covering CPCB timestamp (+-2h) and last 24h fallback if lagged
    win_from = REF_TIMESTAMP_IST - timedelta(hours=2)
    win_to = REF_TIMESTAMP_IST + timedelta(hours=2)
    hist_from = REF_TIMESTAMP_IST - timedelta(hours=24)

    print(
        f"\nComparison at nearest hour to {REF_TIMESTAMP_IST.strftime('%Y-%m-%d %H:%M %Z')} "
        f"(fetching +-2h window: {win_from.strftime('%H:%M')} to {win_to.strftime('%H:%M')} IST):"
    )
    print(
        f"  {'Sensor ID':>9} | {'Param':<6} | {'Units':<8} | {'Matched Hour (IST)':<19} | "
        f"{'Raw Value':>11} | {'Converted (ug/m3)':>17} | {'CPCB Ref':>9}"
    )
    print("  " + "-" * 94)

    for ts_info in target_sensors:
        sid = ts_info["id"]
        p_name = ts_info["param"]
        units = ts_info["units"]

        rows_win = fetch_sensor_hours(sid, api_key, win_from, win_to)
        rows_used = rows_win
        note = ""
        if not rows_used:
            # OpenAQ ingestion lag: fetch last 24h to show nearest available hour
            rows_used = fetch_sensor_hours(sid, api_key, hist_from, win_to)
            note = " (no rows in +-2h; nearest in 24h)"

        if rows_used:
            nearest_dt, raw_val, row_units = min(
                rows_used, key=lambda r: abs((r[0] - REF_TIMESTAMP_IST).total_seconds())
            )
            eff_units = row_units or units
            is_ppb = "ppb" in eff_units.lower()
            conv_val = raw_val * NO2_PPB_TO_UGM3 if (p_name == "no2" and is_ppb) else raw_val
            hour_str = nearest_dt.strftime("%Y-%m-%d %H:%M") + note
            raw_str = f"{raw_val:.2f} {eff_units}"
            conv_str = f"{conv_val:.2f} (from {eff_units})"
        else:
            hour_str = "No data"
            raw_str = "N/A"
            conv_str = "N/A"

        cpcb_val = f"{CPCB_REF[p_name]:.1f}"
        print(
            f"  {str(sid):>9} | {p_name:<6} | {units:<8} | {hour_str:<19} | "
            f"{raw_str:>11} | {conv_str:>17} | {cpcb_val:>9}"
        )


if __name__ == "__main__":
    main()
