"""
Feature Engineering Module for Delhi AQI Prediction.

This module provides the single shared feature-building logic used by
both the training pipeline (Colab) and the inference application (Streamlit).
"""

import pandas as pd

# The exact ordered list of feature column names used for training and prediction (all 12 features)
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

# Core 9 features excluding SO2, CO, and O3 (which differ between Open-Meteo modelled data and CPCB sensors)
FEATURE_COLUMNS_CORE = [
    'aqi_today',
    'aqi_lag1',
    'aqi_lag2',
    'aqi_lag3',
    'aqi_roll7',
    'pm25',
    'pm10',
    'no2',
    'month'
]

# Weather feature columns (today's aggregated meteorological values)
WEATHER_TODAY_COLUMNS = [
    'temp_mean',
    'humidity_mean',
    'wind_mean',
    'rain_sum',
    'pressure_mean'
]

# Weather feature columns (tomorrow's forecast / next-day values)
WEATHER_NEXT_COLUMNS = [
    'temp_next',
    'humidity_next',
    'wind_next',
    'rain_next',
    'pressure_next'
]

# Combined 19 feature columns for model v3 (in exact order)
FEATURE_COLUMNS_V3 = FEATURE_COLUMNS_CORE + WEATHER_TODAY_COLUMNS + WEATHER_NEXT_COLUMNS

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


def build_features_v3(df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the 19 v3 features combining the 9 core pollution/calendar features,
    today's weather metrics, and tomorrow's weather forecast.

    Parameters:
    -----------
    df : pd.DataFrame
        Daily DataFrame with PM2.5, PM10, NO2, and calculated AQI,
        indexed by sorted DatetimeIndex.
    weather_df : pd.DataFrame
        Daily DataFrame with WEATHER_TODAY_COLUMNS, indexed by sorted DatetimeIndex.
        Must include tomorrow's date row so tomorrow's weather can be joined.

    Returns:
    --------
    pd.DataFrame
        DataFrame with the 19 FEATURE_COLUMNS_V3 columns.
    """
    # 1. Validation: DatetimeIndex and chronological sort
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Pollution DataFrame index must be a pandas DatetimeIndex.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Pollution DataFrame index must be sorted chronologically.")

    if not isinstance(weather_df.index, pd.DatetimeIndex):
        raise TypeError("Weather DataFrame index must be a pandas DatetimeIndex.")
    if not weather_df.index.is_monotonic_increasing:
        raise ValueError("Weather DataFrame index must be sorted chronologically.")

    # 2. Check weather columns
    missing_weather = [c for c in WEATHER_TODAY_COLUMNS if c not in weather_df.columns]
    if missing_weather:
        raise ValueError(f"Weather DataFrame is missing required columns: {missing_weather}")

    # 3. Build 9 core features using existing build_features logic
    # For flexibility in live use where SO2/CO/O3 might be omitted, fill missing with NaN
    df_core = df.copy()
    for col in ['SO2', 'CO', 'O3']:
        if col not in df_core.columns:
            df_core[col] = float('nan')
    core_features = build_features(df_core)[FEATURE_COLUMNS_CORE]

    # 4. Construct weather features (today's weather + tomorrow's weather)
    # Tomorrow's weather is obtained by shifting weather_df by -1
    weather_next = weather_df[WEATHER_TODAY_COLUMNS].shift(-1)
    weather_next.columns = WEATHER_NEXT_COLUMNS

    combined_weather = pd.concat([weather_df[WEATHER_TODAY_COLUMNS], weather_next], axis=1)

    # 5. Join weather onto core features
    # Left join ensures that in live use (where df ends on today and weather_df extends to tomorrow),
    # today's row gets tomorrow's weather from weather_next without dropping today's row.
    features_v3 = core_features.join(combined_weather, how='left')

    return features_v3[FEATURE_COLUMNS_V3]


def make_training_table_v3(df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build 19 v3 features and attach both target_delta (AQI change) and target_level (tomorrow AQI),
    then drop rows with any missing values.

    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned daily pollution DataFrame with calculated AQI.
    weather_df : pd.DataFrame
        Daily weather DataFrame with WEATHER_TODAY_COLUMNS.

    Returns:
    --------
    pd.DataFrame
        Complete training table with 19 FEATURE_COLUMNS_V3 plus 'target_level' and 'target_delta'.
    """
    features_v3 = build_features_v3(df, weather_df)
    training_df = features_v3.copy()

    # Target formulations:
    # target_level: tomorrow's calculated AQI
    training_df['target_level'] = df['AQI'].shift(-1)
    # target_delta: daily change in calculated AQI
    training_df['target_delta'] = df['AQI'].shift(-1) - df['AQI']

    # Drop rows with missing values (e.g. initial lag/roll days, and last day with no future target)
    training_clean = training_df.dropna()
    return training_clean

