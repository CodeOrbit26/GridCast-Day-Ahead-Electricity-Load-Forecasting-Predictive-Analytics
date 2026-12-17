"""Baseline models, gradient boosting architectures, training, and hyperparameter tuning."""

from src.models.baselines import BASELINE_MODEL_COLS, MODEL_DISPLAY_NAMES, generate_day_ahead_baseline_forecasts, run_phase03_baselines
from src.models.estimators import (
    CANDIDATE_MODEL_SPECS,
    DailyMultiOutputForecaster,
    ModelSpec,
    PerHorizon24Forecaster,
    build_estimator_from_spec,
    get_algorithm_compatibility_summary,
    get_hourly_feature_cols,
    reconstruct_mw_prediction,
    target_column_for_mode,
)
from src.models.training import fit_spec_on_full_train_pool, run_phase06_gbdt_cv
from src.models.tuning import run_phase07_hpo

__all__ = [
    "BASELINE_MODEL_COLS",
    "CANDIDATE_MODEL_SPECS",
    "MODEL_DISPLAY_NAMES",
    "DailyMultiOutputForecaster",
    "ModelSpec",
    "PerHorizon24Forecaster",
    "build_estimator_from_spec",
    "fit_spec_on_full_train_pool",
    "generate_day_ahead_baseline_forecasts",
    "get_algorithm_compatibility_summary",
    "get_hourly_feature_cols",
    "reconstruct_mw_prediction",
    "run_phase03_baselines",
    "run_phase06_gbdt_cv",
    "run_phase07_hpo",
    "target_column_for_mode",
]
