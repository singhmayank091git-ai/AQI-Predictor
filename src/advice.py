"""
Advice and AQI Category Mapping Module.

Provides official Indian National AQI (CPCB) category mapping,
category colours, precaution texts, and a helper to fetch precautions.
"""

from typing import Union

# ---------------------------------------------------------------------------
# Category colours -- source: CLAUDE.md section 6.5
# Used in app.py to colour the category badge.
# NOTE: Moderate (#FFFF00) needs dark text; Very Poor (#FF0000) and
#       Severe (#C00000) need light (white) text. All others: dark text.
# ---------------------------------------------------------------------------
CATEGORY_COLORS: dict[str, str] = {
    "Good":        "#00B050",
    "Satisfactory":"#92D050",
    "Moderate":    "#FFFF00",
    "Poor":        "#FFC000",
    "Very Poor":   "#FF0000",
    "Severe":      "#C00000",
}

# ---------------------------------------------------------------------------
# Precaution texts -- source: CLAUDE.md section 6.10, word for word.
# ---------------------------------------------------------------------------
PRECAUTIONS: dict[str, str] = {
    "Good":        "No restrictions.",
    "Satisfactory":"Sensitive people should watch for symptoms during long outdoor exertion.",
    "Moderate":    "Sensitive groups should reduce heavy outdoor exercise. Keep medicines handy.",
    "Poor":        "Avoid prolonged outdoor exertion. Children, elderly and patients should stay mostly indoors. Consider a mask outdoors.",
    "Very Poor":   "Avoid outdoor exercise. Keep windows closed. Wear an N95 mask if going out. Use an air purifier if available.",
    "Severe":      "Stay indoors. N95 mask for necessary travel. People with health conditions should consult a doctor if symptoms appear.",
}


def get_advice(category: str) -> str:
    """Return the precaution text for a given CPCB AQI category name."""
    return PRECAUTIONS.get(category, "No advice available for this category.")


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
