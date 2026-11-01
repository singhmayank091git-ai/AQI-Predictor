"""
AQI Calculation Module.

Calculates pollutant sub-indices and overall Air Quality Index (AQI)
according to Central Pollution Control Board (CPCB) India guidelines.
"""

import sys
import math
from pathlib import Path
from typing import Optional, Union

# Ensure project root is in sys.path for direct script execution and package imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.breakpoints import CPCB_BREAKPOINTS
from src.advice import get_category


def sub_index(pollutant: str, value: Optional[Union[float, int]]) -> Optional[float]:
    """
    Calculate the CPCB sub-index for a single pollutant concentration.

    Parameters:
    -----------
    pollutant : str
        Name of pollutant ('PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3').
    value : float, int, or None
        Concentration of the pollutant in its standard units
        (CO in mg/m3; all others in ug/m3).

    Returns:
    --------
    float or None
        Sub-index value (0 to 500), or None if input value is missing/NaN.
    """
    # 1. Check for missing or NaN values
    if value is None:
        return None
    try:
        # Check for NaN (float('nan'))
        if math.isnan(value):
            return None
    except TypeError:
        return None

    # Handle negative sensor noise by clamping to 0
    if value < 0:
        return 0.0

    if pollutant not in CPCB_BREAKPOINTS:
        raise ValueError(
            f"Unknown pollutant '{pollutant}'. Supported: {list(CPCB_BREAKPOINTS.keys())}"
        )

    bands = CPCB_BREAKPOINTS[pollutant]

    # 2. Iterate through standard bands (Good, Satisfactory, Moderate, Poor, Very Poor)
    for i, (category, b_lo, b_hi, i_lo, i_hi) in enumerate(bands):
        if b_hi is not None:
            # If concentration falls within this band
            if value <= b_hi:
                # CPCB linear interpolation formula:
                # sub_index = ((I_hi - I_lo) / (B_hi - B_lo)) * (C - B_lo) + I_lo
                sub = ((i_hi - i_lo) / (b_hi - b_lo)) * (value - b_lo) + i_lo
                return float(sub)
        else:
            # 3. Severe band extrapolation:
            # The CPCB 2014 document does not specify an upper concentration breakpoint (B_hi)
            # for the Severe band (labeled '430+', '250+', etc.).
            # ASSUMPTION TO VERIFY: Extrapolate linearly using the slope of the
            # previous band (Very Poor: 301-400 AQI) and cap the resulting sub-index at 500.
            prev_band = bands[i - 1]
            _, prev_b_lo, prev_b_hi, prev_i_lo, prev_i_hi = prev_band
            prev_slope = (prev_i_hi - prev_i_lo) / (prev_b_hi - prev_b_lo)

            # Extrapolate starting from I_lo (400) at B_lo
            extrapolated_sub = i_lo + prev_slope * (value - b_lo)

            # Cap maximum sub-index at 500
            return float(min(500.0, extrapolated_sub))

    return None


def calculate_aqi(values: dict, verbose: bool = True, min_pollutants: int = 3) -> Optional[dict]:
    """
    Calculate the overall CPCB AQI from a dictionary of pollutant concentrations.

    CPCB Minimum Data Requirement:
    - At least `min_pollutants` valid pollutants must be present (default: 3).
    - At least one of the pollutants must be PM2.5 or PM10.
    If these conditions are not met, returns None with an informative message.

    Parameters:
    -----------
    values : dict
        Dictionary of pollutant concentrations, e.g.
        {'PM2.5': 150.0, 'PM10': 220.0, 'NO2': 45.0, ...}
    verbose : bool, default=True
        Whether to print warning messages if calculation cannot be performed.
    min_pollutants : int, default=3
        Minimum number of valid pollutants required (CPCB standard is 3;
        can be set to 2 for historical training fallback).

    Returns:
    --------
    dict or None:
        - aqi: int (rounded, capped at 500)
        - category: str (CPCB category from advice.py)
        - dominant_pollutant: str (pollutant with highest sub-index)
        - sub_indices: dict (sub-index for each valid pollutant, rounded to 2 decimals)
        - pollutants_used: int (number of pollutants evaluated)
        Returns None if CPCB minimum pollutant requirements are not met.
    """
    if not isinstance(values, dict) or not values:
        if verbose:
            print("[AQI Calc Error] Input values must be a non-empty dictionary.")
        return None

    # Calculate sub-index for all provided pollutants
    valid_sub_indices = {}
    for pollutant, val in values.items():
        if pollutant in CPCB_BREAKPOINTS:
            idx = sub_index(pollutant, val)
            if idx is not None:
                valid_sub_indices[pollutant] = idx

    # CPCB Rule Check 1: At least min_pollutants required
    if len(valid_sub_indices) < min_pollutants:
        if verbose:
            print(
                f"[AQI Calc Warning] Cannot calculate AQI: CPCB rule requires at least {min_pollutants} pollutants, "
                f"but only {len(valid_sub_indices)} valid pollutant(s) provided "
                f"({list(valid_sub_indices.keys())})."
            )
        return None

    # CPCB Rule Check 2: At least one must be PM2.5 or PM10
    has_particulate = ("PM2.5" in valid_sub_indices) or ("PM10" in valid_sub_indices)
    if not has_particulate:
        if verbose:
            print(
                "[AQI Calc Warning] Cannot calculate AQI: CPCB rule requires at least one particulate "
                "pollutant (PM2.5 or PM10) to be monitored."
            )
        return None

    # Overall AQI is the maximum sub-index among all valid pollutants
    dominant_pollutant = max(valid_sub_indices, key=valid_sub_indices.get)
    max_sub = valid_sub_indices[dominant_pollutant]

    # AQI is rounded to the nearest integer and capped at 500
    aqi = min(500, int(round(max_sub)))

    # Determine health category from src/advice.py
    category = get_category(aqi)

    return {
        "aqi": aqi,
        "category": category,
        "dominant_pollutant": dominant_pollutant,
        "sub_indices": {k: round(v, 2) for k, v in valid_sub_indices.items()},
        "pollutants_used": len(valid_sub_indices),
    }


if __name__ == "__main__":
    print("Running verification tests for aqi_calc.py...")

    # 1. CPCB Worked Examples verification
    # Worked Example 1: PM2.5 = 150 gives 300 + (150-120)*100/130 ≈ 323
    pm25_150 = sub_index("PM2.5", 150)
    assert pm25_150 is not None
    assert round(pm25_150) == 323, f"Expected 323 for PM2.5=150, got {pm25_150}"

    # Worked Example 2: PM2.5 = 45 gives 50 + (45-30)*50/30 = 75
    pm25_45 = sub_index("PM2.5", 45)
    assert pm25_45 is not None
    assert round(pm25_45) == 75, f"Expected 75 for PM2.5=45, got {pm25_45}"

    # 2. Band edges for PM2.5: 30, 60, 90, 120, 250 -> 50, 100, 200, 300, 400
    assert round(sub_index("PM2.5", 30)) == 50, f"Expected 50 at edge 30, got {sub_index('PM2.5', 30)}"
    assert round(sub_index("PM2.5", 60)) == 100, f"Expected 100 at edge 60, got {sub_index('PM2.5', 60)}"
    assert round(sub_index("PM2.5", 90)) == 200, f"Expected 200 at edge 90, got {sub_index('PM2.5', 90)}"
    assert round(sub_index("PM2.5", 120)) == 300, f"Expected 300 at edge 120, got {sub_index('PM2.5', 120)}"
    assert round(sub_index("PM2.5", 250)) == 400, f"Expected 400 at edge 250, got {sub_index('PM2.5', 250)}"

    # 3. Severe band extrapolation test (PM2.5 = 380 -> 500, PM2.5 = 600 -> capped at 500)
    assert round(sub_index("PM2.5", 380)) == 500, f"Expected 500 at PM2.5=380, got {sub_index('PM2.5', 380)}"
    assert round(sub_index("PM2.5", 600)) == 500, f"Expected capped 500 at PM2.5=600, got {sub_index('PM2.5', 600)}"

    # 4. Overall calculate_aqi tests
    sample = {"PM2.5": 45, "PM10": 80, "NO2": 35}
    res = calculate_aqi(sample)
    assert res is not None
    assert res["aqi"] == 80  # Max(75, 80, 43.75) is 80 (PM10)
    assert res["dominant_pollutant"] == "PM10"
    assert res["category"] == "Satisfactory"
    assert res["pollutants_used"] == 3

    # 5. CPCB minimum 3 pollutants rule test
    invalid_count = calculate_aqi({"PM2.5": 45, "PM10": 80})
    assert invalid_count is None

    # 6. CPCB at least one particulate (PM2.5 or PM10) rule test
    invalid_no_pm = calculate_aqi({"NO2": 50, "SO2": 30, "CO": 1.2})
    assert invalid_no_pm is None

    # 7. Missing value handling
    assert sub_index("PM2.5", None) is None
    assert sub_index("PM2.5", float("nan")) is None

    # 8. Test min_pollutants=2 option (for model training pipeline fallback)
    res_2pol = calculate_aqi({"PM2.5": 45, "NO2": 35}, min_pollutants=2)
    assert res_2pol is not None
    assert res_2pol["pollutants_used"] == 2
    assert res_2pol["aqi"] == 75

    print("All assertions in aqi_calc.py passed successfully!")
