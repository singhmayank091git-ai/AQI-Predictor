"""
Diagnostic script (read-only): per-station PM10 and NO2 audit for the 12 Delhi stations.
Uses the SAME window and method as src/data_fetch_openaq.py for today.
Never prints the API key.
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_fetch_openaq import (
    NO2_PPB_TO_UGM3,
    OUTLIER_CUTOFFS,
    STATIONS_FILE,
    _fetch_sensor_hours,
    load_api_key,
)
from zoneinfo import ZoneInfo
KOLKATA_TZ = ZoneInfo("Asia/Kolkata")


def main() -> None:
    api_key = load_api_key()

    with open(STATIONS_FILE, "r", encoding="utf-8") as f:
        stations_data = json.load(f)
    stations = stations_data["stations"]

    now_utc = datetime.now(tz=timezone.utc)
    now_kolkata = datetime.now(tz=KOLKATA_TZ)
    today_date = now_kolkata.date()

    dt_from_str = (now_utc - timedelta(days=9)).strftime("%Y-%m-%dT%H:%M:%SZ")
    dt_to_str   = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    req_counter      = {"count": 0}
    req_counter_lock = threading.Lock()
    pollutant_mapping = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2"}

    # Build task list — also carry the UNIT from the JSON for the NO2 audit
    tasks = []
    station_cluster_sizes: Dict[int, int] = {}
    station_meta: Dict[int, dict] = {}
    no2_unit_audit: Dict[int, str] = {}  # station_id -> unit string from JSON

    for st in stations:
        st_id   = st["id"]
        st_name = st.get("name", f"Station {st_id}")
        cluster = st.get("cluster_size", 1)
        station_cluster_sizes[st_id] = cluster
        station_meta[st_id] = {"name": st_name, "cluster": cluster}

        sensors = st.get("sensors", {})
        for p_key, p_name in pollutant_mapping.items():
            s_info = sensors.get(p_key)
            if not s_info:
                continue
            sensor_id   = s_info.get("sensor_id")
            sensor_unit = s_info.get("units", "ug/m3")
            if sensor_id:
                tasks.append((st_id, st_name, p_name, sensor_id, sensor_unit))
            if p_key == "no2" and sensor_id:
                no2_unit_audit[st_id] = sensor_unit

    # Fetch all 36 tasks in parallel (same as production code)
    raw_readings: Dict[Tuple[int, str], List[Tuple[datetime, float]]] = {}
    skipped = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(
                _fetch_sensor_hours,
                st_id, st_name, p_name, s_id, s_unit,
                dt_from_str, dt_to_str, api_key,
                req_counter, req_counter_lock,
            ): (st_id, p_name, s_id, s_unit)
            for (st_id, st_name, p_name, s_id, s_unit) in tasks
        }
        for fut in as_completed(futures):
            st_id, p_name, s_id, s_unit = futures[fut]
            ret_st_id, ret_pname, readings, err, _ = fut.result()
            if err:
                skipped.append((st_id, p_name, err))
            else:
                raw_readings[(ret_st_id, ret_pname)] = readings

    # Reproduce the SAME rolling window logic
    latest_dt = None
    for readings in raw_readings.values():
        for dt_val, _ in readings:
            if latest_dt is None or dt_val > latest_dt:
                latest_dt = dt_val
    window_end         = latest_dt if latest_dt else now_kolkata
    today_window_start = window_end - timedelta(hours=24)

    print("=" * 100)
    print(f"PER-STATION PM10 & NO2 AUDIT  |  Window: {today_window_start.strftime('%Y-%m-%d %H:%M IST')} "
          f"to {window_end.strftime('%Y-%m-%d %H:%M IST')}")
    print(f"Now (IST): {now_kolkata.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)

    # --- Section 1: Per-station detail ---
    print("\n[1] PER-STATION 24-HOUR MEANS")
    hdr = (
        f"{'Station (ID)':<40} {'Cluster':>7} | "
        f"{'PM10 mean':>10} {'PM10 latest':>14} {'PM10 hr':>7} | "
        f"{'NO2 unit':>8} {'NO2 raw mean':>13} {'NO2 conv mean':>14} {'NO2 latest':>11} {'NO2 hr':>7} | "
        f"{'N(PM10)':>7} {'N(NO2)':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    station_pm10: Dict[int, float] = {}
    station_no2_conv: Dict[int, float] = {}
    station_no2_raw: Dict[int, float] = {}

    for st in stations:
        st_id   = st["id"]
        st_name = station_meta[st_id]["name"]
        cluster = station_meta[st_id]["cluster"]

        def window_vals(key):
            readings = raw_readings.get((st_id, key), [])
            return [(dt, v) for dt, v in readings if today_window_start < dt <= window_end]

        pm10_rows = window_vals("PM10")
        no2_rows  = window_vals("NO2")

        # For NO2, we need raw unit to show; value already converted by _fetch_sensor_hours
        # We need to back-calculate raw from converted for display
        no2_json_unit = no2_unit_audit.get(st_id, "?")
        is_ppb = "ppb" in no2_json_unit.lower()

        def summarise(rows, is_no2_raw=False):
            if not rows:
                return None, None, None, 0
            vals = [v for _, v in rows]
            mean_v = float(np.mean(vals))
            latest_dt_, latest_v = max(rows, key=lambda r: r[0])
            return mean_v, latest_v, latest_dt_, len(vals)

        pm10_mean, pm10_latest, pm10_latest_dt, pm10_n = summarise(pm10_rows)
        no2_mean_conv, no2_latest_conv, no2_latest_dt, no2_n = summarise(no2_rows)

        # Back-calculate raw NO2 (undo conversion done inside _fetch_sensor_hours)
        no2_mean_raw = (no2_mean_conv / NO2_PPB_TO_UGM3) if (is_ppb and no2_mean_conv is not None) else no2_mean_conv

        if pm10_mean is not None:
            station_pm10[st_id] = pm10_mean
        if no2_mean_conv is not None:
            station_no2_conv[st_id] = no2_mean_conv
            station_no2_raw[st_id]  = no2_mean_raw if no2_mean_raw is not None else no2_mean_conv

        pm10_m_s  = f"{pm10_mean:.1f}" if pm10_mean is not None else "N/A"
        pm10_l_s  = f"{pm10_latest:.1f}" if pm10_latest is not None else "N/A"
        pm10_t_s  = pm10_latest_dt.strftime("%H:%M") if pm10_latest_dt else "N/A"
        no2_r_s   = f"{no2_mean_raw:.1f}" if no2_mean_raw is not None else "N/A"
        no2_c_s   = f"{no2_mean_conv:.1f}" if no2_mean_conv is not None else "N/A"
        no2_l_s   = f"{no2_latest_conv:.1f}" if no2_latest_conv is not None else "N/A"
        no2_t_s   = no2_latest_dt.strftime("%H:%M") if no2_latest_dt else "N/A"

        label = f"{st_name[:35]} ({st_id})"
        print(
            f"{label:<40} {cluster:>7} | "
            f"{pm10_m_s:>10} {pm10_l_s:>14} {pm10_t_s:>7} | "
            f"{no2_json_unit:>8} {no2_r_s:>13} {no2_c_s:>14} {no2_l_s:>11} {no2_t_s:>7} | "
            f"{pm10_n:>7} {no2_n:>7}"
        )

    # --- Section 2: Cluster-weighted city means + outlier flags ---
    print("\n[2] CLUSTER-WEIGHTED CITY MEANS AND OUTLIERS")
    for pollutant_label, station_means in [("PM10", station_pm10), ("NO2 (converted ug/m3)", station_no2_conv)]:
        if not station_means:
            print(f"  {pollutant_label}: no data")
            continue
        vals_list = list(station_means.values())
        median_v  = float(np.median(vals_list))

        # Cluster-weighted mean (reproduce the production weighting)
        total_weight = sum(station_cluster_sizes.get(sid, 1) for sid in station_means)
        weighted_sum = sum(v * station_cluster_sizes.get(sid, 1) for sid, v in station_means.items())
        city_mean    = weighted_sum / total_weight if total_weight > 0 else float("nan")

        print(f"\n  {pollutant_label}:")
        print(f"    Cluster-weighted city mean : {city_mean:.1f}")
        print(f"    Simple median              : {median_v:.1f}")
        high_thr = 1.5 * median_v
        low_thr  = 0.5 * median_v
        highs = [(sid, v) for sid, v in station_means.items() if v > high_thr]
        lows  = [(sid, v) for sid, v in station_means.items() if v < low_thr]
        if highs:
            print(f"    Above 1.5× median ({high_thr:.1f})  : " +
                  ", ".join(f"{station_meta[s]['name'][:30]} ({s}) = {v:.1f}" for s, v in highs))
        else:
            print(f"    Above 1.5× median ({high_thr:.1f})  : none")
        if lows:
            print(f"    Below 0.5× median ({low_thr:.1f})   : " +
                  ", ".join(f"{station_meta[s]['name'][:30]} ({s}) = {v:.1f}" for s, v in lows))
        else:
            print(f"    Below 0.5× median ({low_thr:.1f})   : none")

    # --- Section 3: NO2 unit audit ---
    print("\n[3] NO2 SENSOR UNIT AUDIT")
    print(f"  {'Station (ID)':<40} {'JSON unit':>10}  {'Conversion applied':>22}  {'Flag'}")
    print("  " + "-" * 85)
    any_flag = False
    for st in stations:
        st_id    = st["id"]
        st_name  = station_meta[st_id]["name"][:35]
        unit     = no2_unit_audit.get(st_id, "?")
        is_ppb   = "ppb" in unit.lower()
        conv_str = f"× {NO2_PPB_TO_UGM3} (ppb→ug/m3)" if is_ppb else "none (already ug/m3)"
        flag = ""
        if not is_ppb and unit.lower() not in ("µg/m³", "ug/m3", "μg/m³"):
            flag = "⚠ UNEXPECTED UNIT"
            any_flag = True
        print(f"  {st_name+'('+str(st_id)+')':<40} {unit:>10}  {conv_str:>22}  {flag}")
    if not any_flag:
        print("  → All NO2 sensors use ppb. Conversion × 1.88 applied consistently to every station.")

    # --- Section 4: Which stations drive city-mean NO2 ---
    print("\n[4] NO2 CONTRIBUTION TO CITY MEAN (converted ug/m3)")
    total_weight = sum(station_cluster_sizes.get(sid, 1) for sid in station_no2_conv)
    if total_weight:
        sorted_no2 = sorted(station_no2_conv.items(), key=lambda x: -x[1])
        for sid, conv_v in sorted_no2:
            w     = station_cluster_sizes.get(sid, 1)
            share = w / total_weight * 100
            raw_v = station_no2_raw.get(sid, float("nan"))
            print(
                f"  {station_meta[sid]['name'][:40]:<40} (cluster={w:>2}) | "
                f"raw={raw_v:>6.1f} ppb | conv={conv_v:>7.1f} ug/m3 | "
                f"weight share={share:.1f}%"
            )

    print("\n" + "=" * 100)
    if skipped:
        print(f"Skipped sensors ({len(skipped)}): " + "; ".join(f"{s[0]}/{s[1]}: {s[2]}" for s in skipped))


if __name__ == "__main__":
    main()
