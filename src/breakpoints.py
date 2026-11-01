"""
CPCB Breakpoints Module for Indian National AQI.

Source: Central Pollution Control Board (CPCB) 2014 National Air Quality Index.
Units:
- PM10: ug/m3 (24-hour average)
- PM2.5: ug/m3 (24-hour average)
- NO2: ug/m3 (24-hour average)
- SO2: ug/m3 (24-hour average)
- O3: ug/m3 (8-hour maximum)
- CO: mg/m3 (8-hour maximum)

Note on CPCB continuous convention:
- In linear interpolation, B_lo is the upper limit of the previous band
  and I_lo is the AQI upper limit of the previous band (the first band starts at 0 and 0).
- The Severe band has no official published upper limit in CPCB 2014 documents.
  Assumption to verify: we extrapolate using the previous band's slope
  (Very Poor: 301-400) and cap the sub-index at 500.
"""

from typing import Optional

# Official CPCB 2014 AQI Categories and AQI ranges
AQI_CATEGORIES = [
    ("Good", 0, 50),
    ("Satisfactory", 51, 100),
    ("Moderate", 101, 200),
    ("Poor", 201, 300),
    ("Very Poor", 301, 400),
    ("Severe", 401, 500),
]

# Standard measurement units for each pollutant
POLLUTANT_UNITS = {
    "PM10": "ug/m3",
    "PM2.5": "ug/m3",
    "NO2": "ug/m3",
    "SO2": "ug/m3",
    "O3": "ug/m3",
    "CO": "mg/m3",
}

# Official CPCB Breakpoint Table (as published in CPCB guidelines)
# Each tuple: (Category, B_lo, B_hi, I_lo, I_hi)
# Using CPCB's continuous boundary convention:
# Band 1: Good (0-50 AQI)
# Band 2: Satisfactory (50-100 AQI)
# Band 3: Moderate (100-200 AQI)
# Band 4: Poor (200-300 AQI)
# Band 5: Very Poor (300-400 AQI)
# Band 6: Severe (400-500 AQI) -> B_hi is None (extrapolated using previous band's slope)
CPCB_BREAKPOINTS = {
    "PM10": [
        ("Good", 0, 50, 0, 50),
        ("Satisfactory", 50, 100, 50, 100),
        ("Moderate", 100, 250, 100, 200),
        ("Poor", 250, 350, 200, 300),
        ("Very Poor", 350, 430, 300, 400),
        ("Severe", 430, None, 400, 500),
    ],
    "PM2.5": [
        ("Good", 0, 30, 0, 50),
        ("Satisfactory", 30, 60, 50, 100),
        ("Moderate", 60, 90, 100, 200),
        ("Poor", 90, 120, 200, 300),
        ("Very Poor", 120, 250, 300, 400),
        ("Severe", 250, None, 400, 500),
    ],
    "NO2": [
        ("Good", 0, 40, 0, 50),
        ("Satisfactory", 40, 80, 50, 100),
        ("Moderate", 80, 180, 100, 200),
        ("Poor", 180, 280, 200, 300),
        ("Very Poor", 280, 400, 300, 400),
        ("Severe", 400, None, 400, 500),
    ],
    "SO2": [
        ("Good", 0, 40, 0, 50),
        ("Satisfactory", 40, 80, 50, 100),
        ("Moderate", 80, 380, 100, 200),
        ("Poor", 380, 800, 200, 300),
        ("Very Poor", 800, 1600, 300, 400),
        ("Severe", 1600, None, 400, 500),
    ],
    "O3": [
        ("Good", 0, 50, 0, 50),
        ("Satisfactory", 50, 100, 50, 100),
        ("Moderate", 100, 168, 100, 200),
        ("Poor", 168, 208, 200, 300),
        ("Very Poor", 208, 748, 300, 400),
        ("Severe", 748, None, 400, 500),
    ],
    "CO": [
        ("Good", 0.0, 1.0, 0, 50),
        ("Satisfactory", 1.0, 2.0, 50, 100),
        ("Moderate", 2.0, 10.0, 100, 200),
        ("Poor", 10.0, 17.0, 200, 300),
        ("Very Poor", 17.0, 34.0, 300, 400),
        ("Severe", 34.0, None, 400, 500),
    ],
}
