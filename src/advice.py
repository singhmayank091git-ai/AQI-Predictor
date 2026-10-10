"""
Advice and AQI Category Mapping Module.

Provides official Indian National AQI (CPCB) category mapping.
"""

from typing import Union


def get_category(aqi: Union[float, int]) -> str:
    """
    Return the official Indian CPCB AQI category for a given AQI value.

    Parameters:
    -----------
    aqi : float or int
        Air Quality Index value.

    Returns:
    --------
    str
        One of 'Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe'.
    """
    if aqi is None:
        raise ValueError("AQI value cannot be None.")

    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"
