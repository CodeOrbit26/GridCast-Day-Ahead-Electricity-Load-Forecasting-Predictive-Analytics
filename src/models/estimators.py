"""Gradient boosting model wrappers, algorithm registry, and multi-horizon strategies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.multioutput import MultiOutputRegressor

from src.features.registry import MODEL_FEATURE_NAMES
from src.config import RANDOM_STATE, TARGET_COL

DAILY_CALENDAR_COLS: tuple[str, ...] = (
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "is_weekend",
    "is_holiday",
    "prev_day_is_holiday",
    "next_day_is_holiday",
    "season_code",
    "is_season_winter",
    "is_season_summer",
    "is_season_monsoon",
    "is_season_post_monsoon",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
)

DAILY_ORIGIN_LOAD_AND_WEATHER_COLS: tuple[str, ...] = (
    "load_at_issue_mw",
    "load_issue_minus_1h_mw",
    "load_issue_1h_change_mw",
    "load_issue_roll24_mean_mw",
    "load_issue_roll24_std_mw",
    "load_issue_roll24_min_mw",
    "load_issue_roll24_max_mw",
    "load_issue_roll168_mean_mw",
    "load_issue_roll168_std_mw",
    "load_issue_roll168_min_mw",
    "load_issue_roll168_max_mw",
    "load_issue_roll30d_peak_mw",
    "load_hist_expanding_peak_mw",
    "rel_load_at_issue",
    "temp_at_issue_c",
    "humidity_at_issue_pct",
    "temp_issue_roll24_mean_c",
    "temp_issue_roll24_max_c",
    "temp_issue_roll24_min_c",
    "temp_issue_roll24_range_c",
    "temp_issue_24h_delta_c",
    "humidity_issue_roll24_mean_pct",
    "cdh_issue_roll24_mean",
)


@dataclass(frozen=True)
class ModelSpec:
    """Configuration specification for a candidate forecasting experiment."""

    model_id: str
    display_name: str
    algorithm_family: str
    strategy: str  # "global_pooled", "per_horizon_24", "direct_multioutput_24d"
    target_mode: str  # "raw_mw" or "ratio"
    params: dict[str, Any]
    justification: str


CANDIDATE_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="hgbr_global_raw_mw",
        display_name="HistGBR (Global Pooled, Raw MW)",
        algorithm_family="HistGradientBoostingRegressor",
        strategy="global_pooled",
        target_mode="raw_mw",
        params={
            "loss": "squared_error",
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.1,
            "random_state": RANDOM_STATE,
        },
        justification="Diagnostic raw-MW GBDT baseline showing non-stationary level ceiling effects.",
    ),
    ModelSpec(
        model_id="hgbr_global_ratio_l2",
        display_name="HistGBR (Global Pooled, Ratio, L2)",
        algorithm_family="HistGradientBoostingRegressor",
        strategy="global_pooled",
        target_mode="ratio",
        params={
            "loss": "squared_error",
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.1,
            "random_state": RANDOM_STATE,
        },
        justification="Histogram GBDT (LightGBM-style binning, native in scikit-learn) predicting causal-level ratio.",
    ),
    ModelSpec(
        model_id="hgbr_global_ratio_l1",
        display_name="HistGBR (Global Pooled, Ratio, L1)",
        algorithm_family="HistGradientBoostingRegressor",
        strategy="global_pooled",
        target_mode="ratio",
        params={
            "loss": "absolute_error",
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.1,
            "random_state": RANDOM_STATE,
        },
        justification="Histogram GBDT optimizing L1 (absolute error) loss aligned directly with MAE/WAPE.",
    ),
    ModelSpec(
        model_id="gbr_exact_global_ratio",
        display_name="Exact GBR (Global Pooled, Ratio)",
        algorithm_family="GradientBoostingRegressor",
        strategy="global_pooled",
        target_mode="ratio",
        params={
            "loss": "squared_error",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_samples_leaf": 20,
            "subsample": 0.85,
            "random_state": RANDOM_STATE,
        },
        justification="Exact-split stochastic gradient boosting comparison against histogram binning.",
    ),
    ModelSpec(
        model_id="hgbr_per_horizon_24_ratio",
        display_name="HistGBR (24 Per-Horizon Models, Ratio)",
        algorithm_family="HistGradientBoostingRegressor x 24",
        strategy="per_horizon_24",
        target_mode="ratio",
        params={
            "loss": "squared_error",
            "max_iter": 180,
            "learning_rate": 0.05,
            "max_leaf_nodes": 23,
            "min_samples_leaf": 15,
            "l2_regularization": 0.5,
            "random_state": RANDOM_STATE,
        },
        justification="Separate specialized GBDT per target hour (0..23) avoiding cross-hour tree compromises.",
    ),
    ModelSpec(
        model_id="hgbr_direct_multioutput_24d_ratio",
        display_name="HistGBR (Direct 24-Output Daily, Ratio)",
        algorithm_family="MultiOutputRegressor(HistGradientBoostingRegressor)",
        strategy="direct_multioutput_24d",
        target_mode="ratio",
        params={
            "loss": "squared_error",
            "max_iter": 180,
            "learning_rate": 0.05,
            "max_leaf_nodes": 23,
            "min_samples_leaf": 15,
            "l2_regularization": 0.5,
            "random_state": RANDOM_STATE,
        },
        justification="Direct multi-output forecast predicting the complete 24-hour ratio vector from D-1 origin state.",
    ),
    ModelSpec(
        model_id="rf_global_ratio_ref",
        display_name="Random Forest (Global Pooled, Ratio Ref)",
        algorithm_family="RandomForestRegressor",
        strategy="global_pooled",
        target_mode="ratio",
        params={
            "n_estimators": 150,
            "min_samples_leaf": 4,
            "max_features": 0.5,
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
        },
        justification="Bagging tree-ensemble benchmark to verify boosting improvement over random forests.",
    ),
)


class PerHorizon24Forecaster(BaseEstimator, RegressorMixin):
    """Trains 24 independent regressors, one for each target hour of day (0..23)."""

    def __init__(self, estimator_params: dict[str, Any] | None = None) -> None:
        self.estimator_params = dict(estimator_params or {})
        self.models_: dict[int, HistGradientBoostingRegressor] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "PerHorizon24Forecaster":
        if "hour" not in X.columns:
            raise ValueError("PerHorizon24Forecaster requires 'hour' column in X.")
        y_arr = np.asarray(y, dtype="float64")
        hours = X["hour"].to_numpy(dtype="int64")
        self.models_ = {}
        for h in range(24):
            mask = hours == h
            if not mask.any():
                raise ValueError(f"No training observations available for hour {h}.")
            params = dict(self.estimator_params)
            if "random_state" in params and params["random_state"] is not None:
                params["random_state"] = int(params["random_state"]) + h
            model = HistGradientBoostingRegressor(**params)
            model.fit(X.loc[mask], y_arr[mask])
            self.models_[h] = model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("PerHorizon24Forecaster has not been fitted.")
        hours = X["hour"].to_numpy(dtype="int64")
        preds = np.empty(len(X), dtype="float64")
        for h in range(24):
            mask = hours == h
            if mask.any():
                preds[mask] = self.models_[h].predict(X.loc[mask])
        return preds


def build_daily_origin_design(
    hourly_df: pd.DataFrame,
    target_col: str = "target_ratio_to_causal_level",
    require_complete_days: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    """Pivot hourly engineered rows into 1 daily origin row per calendar day (00..23).

    Returns:
        X_daily: Feature matrix indexed by target calendar date (1 row per day).
        Y_daily: 24-column target matrix (h_00..h_23) if ``target_col`` is present, else None.
        meta_daily: Mapping columns including ``level_mw`` (load_issue_roll24_mean_mw) and
                    ``is_observed`` matrix / counts per day.
    """
    if "hour" not in hourly_df.columns:
        raise ValueError("hourly_df must contain 'hour' column.")

    work = hourly_df.copy()
    work["_day"] = work.index.normalize()

    day_counts = work.groupby("_day").size()
    complete_days = day_counts[day_counts == 24].index.sort_values()
    if require_complete_days and len(complete_days) != len(day_counts):
        raise ValueError("All days in daily-origin design must contain exactly 24 hours.")
    work = work[work["_day"].isin(complete_days)].copy()

    # Static daily calendar & D-1 issue-origin features (taken at hour==0 of day D)
    h0 = work[work["hour"] == 0].set_index("_day").sort_index()
    static_cols = list(DAILY_CALENDAR_COLS) + list(DAILY_ORIGIN_LOAD_AND_WEATHER_COLS)
    X_parts = [h0[static_cols].copy()]

    # Full 24-hour shape vectors known at issue_ts (D-1 same-hour & matching daytype)
    for prefix, col in [
        ("prev_day_rel_h", "rel_load_prev_day_same_hour"),
        ("daytype_rel_h", "rel_load_latest_same_daytype"),
        ("prev_day_temp_h", "temp_prev_day_same_hour_c"),
    ]:
        piv = work.pivot(index="_day", columns="hour", values=col).reindex(
            index=h0.index, columns=range(24)
        )
        piv.columns = [f"{prefix}{h:02d}" for h in range(24)]
        X_parts.append(piv)

    X_daily = pd.concat(X_parts, axis=1)

    Y_daily = None
    if target_col in work.columns:
        Y_daily = work.pivot(index="_day", columns="hour", values=target_col).reindex(
            index=h0.index, columns=range(24)
        )
        Y_daily.columns = [f"y_h{h:02d}" for h in range(24)]

    obs_piv = work.pivot(index="_day", columns="hour", values="is_observed").reindex(
        index=h0.index, columns=range(24)
    )
    meta_daily = pd.DataFrame(
        {
            "level_mw": h0["load_issue_roll24_mean_mw"].to_numpy(dtype="float64"),
            "all_hours_observed": obs_piv.all(axis=1).to_numpy(dtype=bool),
        },
        index=h0.index,
    )
    return X_daily, Y_daily, meta_daily


class DailyMultiOutputForecaster(BaseEstimator, RegressorMixin):
    """Direct 24-output daily-origin forecaster using MultiOutputRegressor(HistGBR)."""

    def __init__(self, estimator_params: dict[str, Any] | None = None) -> None:
        self.estimator_params = dict(estimator_params or {})
        self.model_: MultiOutputRegressor | None = None
        self.feature_cols_: list[str] = []

    def fit(self, hourly_train_df: pd.DataFrame, target_col: str) -> "DailyMultiOutputForecaster":
        X_daily, Y_daily, meta = build_daily_origin_design(
            hourly_train_df, target_col=target_col, require_complete_days=False
        )
        assert Y_daily is not None
        valid_days = meta["all_hours_observed"].to_numpy(dtype=bool)
        if not valid_days.any():
            raise ValueError("No fully observed 24h days available to train DailyMultiOutputForecaster.")
        self.feature_cols_ = list(X_daily.columns)
        base = HistGradientBoostingRegressor(**self.estimator_params)
        self.model_ = MultiOutputRegressor(base)
        self.model_.fit(X_daily.loc[valid_days, self.feature_cols_], Y_daily.loc[valid_days])
        return self

    def predict_hourly(self, hourly_df: pd.DataFrame) -> np.ndarray:
        """Predict 24 hourly outputs per day and align back to ``hourly_df`` index."""
        if self.model_ is None:
            raise RuntimeError("DailyMultiOutputForecaster has not been fitted.")
        X_daily, _, _ = build_daily_origin_design(
            hourly_df, target_col="_missing_unused", require_complete_days=True
        )
        Y_hat = self.model_.predict(X_daily[self.feature_cols_])  # shape (n_days, 24)
        pred_wide = pd.DataFrame(Y_hat, index=X_daily.index, columns=range(24))
        # Map cleanly back to exact hourly_df order
        days = hourly_df.index.normalize()
        hours = hourly_df["hour"].to_numpy(dtype="int64")
        out = np.empty(len(hourly_df), dtype="float64")
        day_lookup = {d: i for i, d in enumerate(pred_wide.index)}
        Y_arr = pred_wide.to_numpy(dtype="float64")
        for row_idx, (d, h) in enumerate(zip(days, hours)):
            out[row_idx] = Y_arr[day_lookup[d], h]
        return out


def build_estimator_from_spec(spec: ModelSpec) -> BaseEstimator:
    """Instantiate an untrained estimator corresponding to ``spec``."""
    if spec.strategy == "global_pooled":
        if spec.algorithm_family == "HistGradientBoostingRegressor":
            return HistGradientBoostingRegressor(**spec.params)
        if spec.algorithm_family == "GradientBoostingRegressor":
            return GradientBoostingRegressor(**spec.params)
        if spec.algorithm_family == "RandomForestRegressor":
            return RandomForestRegressor(**spec.params)
    elif spec.strategy == "per_horizon_24":
        return PerHorizon24Forecaster(estimator_params=spec.params)
    elif spec.strategy == "direct_multioutput_24d":
        return DailyMultiOutputForecaster(estimator_params=spec.params)
    raise ValueError(f"Unsupported model spec: {spec.model_id}")


def specs_to_records() -> list[dict[str, Any]]:
    """Serialize candidate model specs for experiment tracking."""
    return [asdict(s) for s in CANDIDATE_MODEL_SPECS]


def get_algorithm_compatibility_summary() -> dict[str, dict[str, str]]:
    """Document gradient boosting library evaluation and compatibility justification."""
    return {
        "HistGradientBoostingRegressor": {
            "status": "SELECTED (Built-in scikit-learn 1.9.1)",
            "reason": "Native histogram-based GBDT (LightGBM-inspired) inside course .venv/requirements.txt; fast, deterministic, supports L1/L2/quantile losses.",
        },
        "GradientBoostingRegressor": {
            "status": "SELECTED (Built-in scikit-learn 1.9.1)",
            "reason": "Exact-split stochastic gradient boosting comparison without extra dependencies.",
        },
        "XGBoost": {
            "status": "DEFERRED (Not installed in .venv)",
            "reason": "Absent from requirements.txt/.venv; avoided unnecessary binary dependency bloat while histogram GBDT covers tree boosting thoroughly.",
        },
        "LightGBM": {
            "status": "DEFERRED (Not installed in .venv)",
            "reason": "Absent from requirements.txt/.venv; HistGradientBoostingRegressor implements the same histogram-binning leaf-wise paradigm natively.",
        },
        "CatBoost": {
            "status": "DEFERRED (Not installed in .venv)",
            "reason": "Absent from requirements.txt/.venv; numeric/cyclical/one-hot engineered features already require no high-cardinality categorical encoding.",
        },
    }


def get_hourly_feature_cols() -> list[str]:
    """Return the canonical Phase 04 hourly feature list."""
    return list(MODEL_FEATURE_NAMES)


def reconstruct_mw_prediction(
    raw_pred: np.ndarray,
    target_mode: str,
    causal_level_mw: np.ndarray,
) -> np.ndarray:
    """Convert raw model prediction (MW or ratio) back to MW."""
    if target_mode == "raw_mw":
        return np.asarray(raw_pred, dtype="float64")
    if target_mode == "ratio":
        return np.asarray(raw_pred, dtype="float64") * np.asarray(causal_level_mw, dtype="float64")
    raise ValueError(f"Unknown target_mode: {target_mode}")


def target_column_for_mode(target_mode: str) -> str:
    """Return dataframe target column name for the given target_mode."""
    if target_mode == "raw_mw":
        return TARGET_COL
    if target_mode == "ratio":
        return "target_ratio_to_causal_level"
    raise ValueError(f"Unknown target_mode: {target_mode}")
