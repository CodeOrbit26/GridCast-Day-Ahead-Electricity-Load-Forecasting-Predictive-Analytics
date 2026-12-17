"""Leakage-safe day-ahead feature engineering and scaler modules."""

from src.features.calendar import build_calendar_and_cyclical_features
from src.features.historical_load import build_historical_load_features
from src.features.pipeline import (
    NON_SCALED_BINARY_OR_CODE_COLS,
    TrainOnlyFeatureScaler,
    analyze_feature_correlations,
    build_day_ahead_features,
    build_engineered_dataset,
    extract_holiday_dates,
    run_phase04_feature_engineering,
)
from src.features.registry import (
    BLOCKED_FEATURE_NAMES,
    FEATURE_REGISTRY,
    MODEL_FEATURE_NAMES,
    FeatureSpec,
    build_availability_matrix_list,
)
from src.features.weather import build_pre_issue_weather_features

__all__ = [
    "BLOCKED_FEATURE_NAMES",
    "FEATURE_REGISTRY",
    "MODEL_FEATURE_NAMES",
    "NON_SCALED_BINARY_OR_CODE_COLS",
    "FeatureSpec",
    "TrainOnlyFeatureScaler",
    "analyze_feature_correlations",
    "build_availability_matrix_list",
    "build_calendar_and_cyclical_features",
    "build_day_ahead_features",
    "build_engineered_dataset",
    "build_historical_load_features",
    "build_pre_issue_weather_features",
    "extract_holiday_dates",
    "run_phase04_feature_engineering",
]
