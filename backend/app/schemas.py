"""Strict Pydantic request and response contracts for the Day-Ahead Load Forecaster API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api_version: str
    default_model_id: str
    default_model_loaded: bool
    inferable_models_count: int
    total_artifacts_count: int
    dataset_rows: int
    history_start: str
    history_end: str
    timezone: str


class MetricSnapshot(BaseModel):
    mae_mw: float
    rmse_mw: float
    mape_pct: float | None = None
    wape_pct: float
    smape_pct: float | None = None
    mbe_mw: float
    r2: float


class ModelArtifactSummary(BaseModel):
    artifact_id: str
    model_id: str | None = None
    display_name: str
    artifact_role: Literal["forecasting_model", "preprocessor_scaler"]
    algorithm_family: str
    strategy: str
    target_mode: str | None = None
    size_kb: float
    is_default: bool
    is_inferable: bool
    is_loaded: bool
    feature_count: int
    params: dict[str, Any] = Field(default_factory=dict)
    cv_total_fit_seconds: float | None = None
    full_train_fit_seconds: float | None = None
    metrics_2024_cv: MetricSnapshot | None = None
    metrics_2025_test: MetricSnapshot | None = None
    description: str


class ModelsResponse(BaseModel):
    default_model_id: str
    inferable_count: int
    total_artifacts_count: int
    total_storage_mb: float
    max_cached_models: int
    models: list[ModelArtifactSummary]


class LeaderboardEntry(BaseModel):
    rank: int
    model_id: str
    display_name: str
    category: Literal["approved", "gradient_boosting", "random_forest", "linear", "baseline"]
    algorithm_family: str
    target_mode: str | None = None
    is_inferable: bool
    mae_mw: float
    rmse_mw: float
    mape_pct: float | None = None
    wape_pct: float
    smape_pct: float | None = None
    mbe_mw: float
    r2: float
    delta_mae_vs_baseline_mw: float | None = None
    mae_gain_vs_baseline_pct: float | None = None
    cv_2024_mae_mw: float | None = None
    cv_total_fit_seconds: float | None = None
    full_train_fit_seconds: float | None = None


class GeneralizationRow(BaseModel):
    model: str
    cv_2024_mae: float
    test_2025_mae: float
    mae_shift_mw: float
    cv_2024_wape: float
    test_2025_wape: float
    wape_shift_pct: float
    cv_2024_mbe: float
    test_2025_mbe: float
    cv_2024_r2: float
    test_2025_r2: float


class MetricsResponse(BaseModel):
    evaluation_window_2025: str
    evaluation_window_2024_cv: str
    reference_baseline: str
    leaderboard: list[LeaderboardEntry]
    generalization: list[GeneralizationRow]


class ForecastRequest(BaseModel):
    forecast_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", examples=["2026-01-01"])
    model_id: str = Field(default="tuned_gbr_trial24", pattern=r"^[a-zA-Z0-9_-]{3,64}$")
    issue_hour: int = Field(default=23, ge=0, le=23)
    is_holiday: bool = False


class HourlyPrediction(BaseModel):
    timestamp: str
    forecast_date: str
    hour: int = Field(..., ge=0, le=23)
    forecast_horizon_h: int = Field(..., ge=1, le=24)
    predicted_demand_mw: float
    causal_level_mw: float
    is_holiday: int


class ForecastSummary(BaseModel):
    status: str
    n_hours: int
    forecast_date: str
    min_mw: float
    mean_mw: float
    max_mw: float
    peak_hour: int
    peak_timestamp: str
    trough_hour: int
    trough_timestamp: str
    total_energy_mwh: float


class ForecastResponse(BaseModel):
    forecast_id: str
    forecast_date: str
    issue_hour: int
    issue_hour_matches_training: bool
    issue_timestamp: str
    timezone: str
    generated_at_utc: str
    model_id: str
    model_display_name: str
    model_version: str
    algorithm_family: str
    target_mode: str
    causal_level_mw: float
    imputed_hours_in_history: int
    history_rows_used: int
    history_start: str
    history_end: str
    summary: ForecastSummary
    predictions: list[HourlyPrediction]


class ForecastHistoryItem(BaseModel):
    forecast_id: str
    forecast_date: str
    model_id: str
    model_display_name: str
    model_version: str
    issue_hour: int
    issue_timestamp: str
    generated_at_utc: str
    total_energy_mwh: float
    mean_mw: float
    max_mw: float
    min_mw: float
    peak_hour: int
    peak_timestamp: str


class ForecastHistoryListResponse(BaseModel):
    total: int
    items: list[ForecastHistoryItem]


class ErrorSlicePoint(BaseModel):
    label: str
    order_key: int
    n_hours: int
    actual_mean_mw: float | None = None
    pred_mean_mw: float | None = None
    mae_mw: float
    rmse_mw: float
    mape_pct: float | None = None
    wape_pct: float
    mbe_mw: float
    p95_abs_err_mw: float | None = None
    max_abs_err_mw: float | None = None
    baseline_mae_mw: float | None = None
    gain_vs_baseline_pct: float | None = None


class WorstDayCase(BaseModel):
    date: str
    fold_id: int | None = None
    season: str
    weekday: str
    is_holiday: int
    mae_mw: float
    wape_pct: float
    mbe_mw: float
    max_abs_err_mw: float
    daily_temp_delta_c: float | None = None
    day_load_jump_mw: float | None = None
    actual_peak_mw: float | None = None
    pred_peak_mw: float | None = None
    failure_category: str
    proven_evidence: str


class AttributionBucket(BaseModel):
    threshold_mw: int
    total_severe_hours: int
    driver_bucket: str
    count_hours: int
    share_pct: float


class ErrorAnalysisResponse(BaseModel):
    dataset: Literal["cv2024", "test2025"]
    scope_description: str
    overall_metrics: MetricSnapshot
    by_hour: list[ErrorSlicePoint]
    by_horizon: list[ErrorSlicePoint]
    by_weekday: list[ErrorSlicePoint]
    by_month: list[ErrorSlicePoint]
    by_demand_regime: list[ErrorSlicePoint]
    peak_exceedance_2025: dict[str, Any] | None = None
    worst_days_title: str
    worst_days: list[WorstDayCase]
    attribution_scope_note: str
    extreme_error_attribution_2024: list[AttributionBucket]
