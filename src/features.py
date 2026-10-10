"""
Feature Engineering Module for Delhi AQI Prediction.

This module provides the single shared feature-building logic used by
both the training pipeline (Colab) and the inference application (Streamlit).
"""

import pandas as pd

# The exact ordered list of feature column names used for training and prediction
FEATURE_COLUMNS = [
    'aqi_today',
    'aqi_lag1',
    'aqi_lag2',
    'aqi_lag3',
    'aqi_roll7',
    'pm25',
    'pm10',
    'no2',
    'so2',
    'co',
    'o3',
    'month'
]

# Required raw columns expected in the input dataframe
REQUIRED_RAW_COLUMNS = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build engineered features from daily pollutant and AQI data.

    Parameters:
    -----------
    df : pd.DataFrame
        Daily DataFrame with a sorted DatetimeIndex and required raw columns
        ('PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI').

    Returns:
    --------
    pd.DataFrame
        DataFrame with only the columns in FEATURE_COLUMNS, in exact order.
    """
    # 1. Validation: Ensure index is a DatetimeIndex and is sorted chronologically
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Input DataFrame index must be a pandas DatetimeIndex.")
    
    if not df.index.is_monotonic_increasing:
        raise ValueError("Input DataFrame index must be sorted chronologically.")

    # 2. Validation: Ensure all required raw columns exist
    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required columns: {missing_cols}")

    # 3. Create a working copy to avoid modifying the original dataframe
    features = pd.DataFrame(index=df.index)

    # 4. AQI-based features
    features['aqi_today'] = df['AQI']
    features['aqi_lag1'] = df['AQI'].shift(1)   # AQI 1 day ago (yesterday)
    features['aqi_lag2'] = df['AQI'].shift(2)   # AQI 2 days ago
    features['aqi_lag3'] = df['AQI'].shift(3)   # AQI 3 days ago
    
    # 7-day rolling average of AQI including today (requires all 7 days present)
    features['aqi_roll7'] = df['AQI'].rolling(window=7, min_periods=7).mean()

    # 5. Rename pollutant concentrations to standard snake_case
    features['pm25'] = df['PM2.5']
    features['pm10'] = df['PM10']
    features['no2'] = df['NO2']
    features['so2'] = df['SO2']
    features['co'] = df['CO']
    features['o3'] = df['O3']

    # 6. Calendar feature: Month of the year (1 to 12) to capture seasonal pollution spikes
    features['month'] = df.index.month

    # 7. Return only FEATURE_COLUMNS in exact specified order
    return features[FEATURE_COLUMNS]


def make_training_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features and attach the target (tomorrow's AQI) on a full daily calendar,
    then drop rows with any missing values.

    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned daily DataFrame with full calendar timeline.

    Returns:
    --------
    pd.DataFrame
        Training table with all FEATURE_COLUMNS plus 'target', with no NaN values.
    """
    # Build features on the complete daily timeline first
    features_df = build_features(df)

    # Create target: tomorrow's AQI (shift -1 pulls the next day's AQI into today's row)
    target = df['AQI'].shift(-1)

    # Combine features and target
    training_df = features_df.copy()
    training_df['target'] = target

    # Drop rows with any NaN (e.g. initial rolling/lag days, last day with no future target, or sensor downtime)
    training_clean = training_df.dropna()

    return training_clean
