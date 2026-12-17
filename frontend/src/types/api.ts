export interface HealthResponse {
  status: "ok" | "degraded";
  api_version: string;
  default_model_id: string;
  default_model_loaded: boolean;
  inferable_models_count: number;
  total_artifacts_count: number;
  dataset_rows: number;
  history_start: string;
  history_end: string;
  timezone: string;
}

export interface MetricSnapshot {
  mae_mw: number;
  rmse_mw: number;
  mape_pct: number | null;
  wape_pct: number;
  smape_pct: number | null;
  mbe_mw: number;
  r2: number;
}

export interface ModelArtifactSummary {
  artifact_id: string;
  model_id: string | null;
  display_name: string;
  artifact_role: "forecasting_model" | "preprocessor_scaler";
  algorithm_family: string;
  strategy: string;
  target_mode: string | null;
  size_kb: number;
  is_default: boolean;
  is_inferable: boolean;
  is_loaded: boolean;
  feature_count: number;
  params: Record<string, unknown>;
  cv_total_fit_seconds: number | null;
  full_train_fit_seconds: number | null;
  metrics_2024_cv: MetricSnapshot | null;
  metrics_2025_test: MetricSnapshot | null;
  description: string;
}

export interface ModelsResponse {
  default_model_id: string;
  inferable_count: number;
  total_artifacts_count: number;
  total_storage_mb: number;
  max_cached_models: number;
  models: ModelArtifactSummary[];
}

export interface LeaderboardEntry {
  rank: number;
  model_id: string;
  display_name: string;
  category: "approved" | "gradient_boosting" | "random_forest" | "linear" | "baseline";
  algorithm_family: string;
  target_mode: string | null;
  is_inferable: boolean;
  mae_mw: number;
  rmse_mw: number;
  mape_pct: number | null;
  wape_pct: number;
  smape_pct: number | null;
  mbe_mw: number;
  r2: number;
  delta_mae_vs_baseline_mw: number | null;
  mae_gain_vs_baseline_pct: number | null;
  cv_2024_mae_mw: number | null;
  cv_total_fit_seconds: number | null;
  full_train_fit_seconds: number | null;
}

export interface GeneralizationRow {
  model: string;
  cv_2024_mae: number;
  test_2025_mae: number;
  mae_shift_mw: number;
  cv_2024_wape: number;
  test_2025_wape: number;
  wape_shift_pct: number;
  cv_2024_mbe: number;
  test_2025_mbe: number;
  cv_2024_r2: number;
  test_2025_r2: number;
}

export interface MetricsResponse {
  evaluation_window_2025: string;
  evaluation_window_2024_cv: string;
  reference_baseline: string;
  leaderboard: LeaderboardEntry[];
  generalization: GeneralizationRow[];
}

export interface HourlyPrediction {
  timestamp: string;
  forecast_date: string;
  hour: number;
  forecast_horizon_h: number;
  predicted_demand_mw: number;
  causal_level_mw: number;
  is_holiday: number;
}

export interface ForecastSummary {
  status: string;
  n_hours: number;
  forecast_date: string;
  min_mw: number;
  mean_mw: number;
  max_mw: number;
  peak_hour: number;
  peak_timestamp: string;
  trough_hour: number;
  trough_timestamp: string;
  total_energy_mwh: number;
}

export interface ForecastRequest {
  forecast_date: string;
  model_id: string;
  issue_hour: number;
  is_holiday: boolean;
}

export interface ForecastResponse {
  forecast_id: string;
  forecast_date: string;
  issue_hour: number;
  issue_hour_matches_training: boolean;
  issue_timestamp: string;
  timezone: string;
  generated_at_utc: string;
  model_id: string;
  model_display_name: string;
  model_version: string;
  algorithm_family: string;
  target_mode: string;
  causal_level_mw: number;
  imputed_hours_in_history: number;
  history_rows_used: number;
  history_start: string;
  history_end: string;
  summary: ForecastSummary;
  predictions: HourlyPrediction[];
}

export interface ForecastHistoryItem {
  forecast_id: string;
  forecast_date: string;
  model_id: string;
  model_display_name: string;
  model_version: string;
  issue_hour: number;
  issue_timestamp: string;
  generated_at_utc: string;
  total_energy_mwh: number;
  mean_mw: number;
  max_mw: number;
  min_mw: number;
  peak_hour: number;
  peak_timestamp: string;
}

export interface ForecastHistoryListResponse {
  total: number;
  items: ForecastHistoryItem[];
}

export interface ErrorSlicePoint {
  label: string;
  order_key: number;
  n_hours: number;
  actual_mean_mw: number | null;
  pred_mean_mw: number | null;
  mae_mw: number;
  rmse_mw: number;
  mape_pct: number | null;
  wape_pct: number;
  mbe_mw: number;
  p95_abs_err_mw: number | null;
  max_abs_err_mw: number | null;
  baseline_mae_mw: number | null;
  gain_vs_baseline_pct: number | null;
}

export interface WorstDayCase {
  date: string;
  fold_id: number | null;
  season: string;
  weekday: string;
  is_holiday: number;
  mae_mw: number;
  wape_pct: number;
  mbe_mw: number;
  max_abs_err_mw: number;
  daily_temp_delta_c: number | null;
  day_load_jump_mw: number | null;
  actual_peak_mw: number | null;
  pred_peak_mw: number | null;
  failure_category: string;
  proven_evidence: string;
}

export interface AttributionBucket {
  threshold_mw: number;
  total_severe_hours: number;
  driver_bucket: string;
  count_hours: number;
  share_pct: number;
}

export interface ErrorAnalysisResponse {
  dataset: "cv2024" | "test2025";
  scope_description: string;
  overall_metrics: MetricSnapshot;
  by_hour: ErrorSlicePoint[];
  by_horizon: ErrorSlicePoint[];
  by_weekday: ErrorSlicePoint[];
  by_month: ErrorSlicePoint[];
  by_demand_regime: ErrorSlicePoint[];
  peak_exceedance_2025: Record<string, number> | null;
  worst_days_title: string;
  worst_days: WorstDayCase[];
  attribution_scope_note: string;
  extreme_error_attribution_2024: AttributionBucket[];
}
