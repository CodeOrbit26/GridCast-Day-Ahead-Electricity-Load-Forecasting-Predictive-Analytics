"""Leakage-free baseline day-ahead load forecasting models (Phase 03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DEMAND_PARQUET_PATH,
    DEFAULT_ISSUE_HOUR,
    MARKET_ISSUE_HOUR,
    TARGET_COL,
    TEST_START,
    resolve_output_dirs,
)
from src.data.eda import load_validated_demand
from src.evaluation.metrics import (
    compute_hourly_error_breakdown,
    compute_regression_metrics,
    evaluate_predictions_table,
)
from src.features.calendar import classify_day_type as _classify_day_type
from src.utils.splitting import iter_day_ahead_origins

BASELINE_MODEL_COLS: tuple[str, ...] = (
    "naive_persistence",
    "prev_day_same_hour",
    "prev_week_same_hour",
    "seasonal_naive_daytype",
    "seasonal_naive_4wk_avg",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "naive_persistence": "Naive (Issue-Time Persistence)",
    "prev_day_same_hour": "Previous-Day Same-Hour",
    "prev_week_same_hour": "Previous-Week Same-Hour (Lag 168h)",
    "seasonal_naive_daytype": "Seasonal-Naive (Latest Matching Day-Type)",
    "seasonal_naive_4wk_avg": "Seasonal-Naive (4-Week Similar-Day Avg)",
}


def predict_naive_persistence(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Flat persistence equal to the last observed demand at forecast issue time."""
    last_known = float(history_df[TARGET_COL].iloc[-1])
    return np.full(len(target_index), last_known, dtype="float64")


def predict_prev_day_same_hour(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Latest available observation at the same hour of day <= issue_ts.

    When issue_hour == 23 on D-1, every target hour on day D uses D-1 (lag 24h).
    When issue_hour < 23, target hours > issue_hour fall back causally to D-2 (lag 48h).
    """
    max_hist_ts = history_df.index.max()
    series = history_df[TARGET_COL]
    preds = np.empty(len(target_index), dtype="float64")
    for i, ts in enumerate(target_index):
        candidate = ts - pd.Timedelta(days=1)
        while candidate > max_hist_ts or candidate not in series.index:
            candidate -= pd.Timedelta(days=1)
            if candidate < history_df.index.min():
                raise ValueError(f"Insufficient history for prev_day_same_hour at {ts}.")
        preds[i] = float(series.loc[candidate])
    return preds


def predict_prev_week_same_hour(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Same hour exactly 7 days earlier (168h lag)."""
    series = history_df[TARGET_COL]
    lookup_idx = target_index - pd.Timedelta(days=7)
    if lookup_idx.max() > history_df.index.max() or not lookup_idx.isin(series.index).all():
        raise ValueError(f"Insufficient history for prev_week_same_hour at {target_index[0]}.")
    return series.loc[lookup_idx].to_numpy(dtype="float64")


def predict_seasonal_naive_daytype(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    target_is_holiday: int,
) -> np.ndarray:
    """Most recent complete historical day matching the target day-type regime."""
    target_regime = _classify_day_type(target_index[0], target_is_holiday)
    max_hist_ts = history_df.index.max()
    # Last complete calendar day whose 23:00 reading is <= issue_ts
    latest_complete_day = (max_hist_ts - pd.Timedelta(hours=23)).normalize()
    earliest_day = history_df.index.min().normalize()

    series = history_df[TARGET_COL]
    hol_series = history_df["is_holiday"]

    day_cursor = latest_complete_day
    while day_cursor >= earliest_day:
        day_end = day_cursor + pd.Timedelta(hours=23)
        if day_cursor in series.index and day_end in series.index:
            cand_hol = int(hol_series.loc[day_cursor])
            if _classify_day_type(day_cursor, cand_hol) == target_regime:
                day_slice = pd.date_range(day_cursor, day_end, freq="h", tz=target_index.tz)
                if len(day_slice) == len(target_index) and day_slice.isin(series.index).all():
                    return series.loc[day_slice].to_numpy(dtype="float64")
        day_cursor -= pd.Timedelta(days=1)

    # Defensive fallback if no prior matching holiday exists in available history
    return predict_prev_week_same_hour(history_df, target_index)


def predict_seasonal_naive_4wk_avg(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Mean of the prior 4 weeks at the same weekday and hour (lags 168..672h)."""
    series = history_df[TARGET_COL]
    stacked = []
    for weeks_back in range(1, 5):
        lookup_idx = target_index - pd.Timedelta(days=7 * weeks_back)
        if lookup_idx.max() > history_df.index.max() or not lookup_idx.isin(series.index).all():
            raise ValueError(
                f"Insufficient history for 4-week seasonal average at {target_index[0]}."
            )
        stacked.append(series.loc[lookup_idx].to_numpy(dtype="float64"))
    return np.mean(np.vstack(stacked), axis=0)


def generate_day_ahead_baseline_forecasts(
    df: pd.DataFrame,
    start_ts: str | pd.Timestamp = TEST_START,
    end_ts: str | pd.Timestamp | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
) -> pd.DataFrame:
    """Generate strict chronological 24h-ahead predictions for all baseline models."""
    chunks: list[pd.DataFrame] = []

    for _, issue_ts, history_df, target_index in iter_day_ahead_origins(
        df=df, start_ts=start_ts, end_ts=end_ts, issue_hour=issue_hour
    ):
        # Deterministic target-day calendar holiday flag (known ahead of time)
        target_is_holiday = int(df.loc[target_index[0], "is_holiday"])
        target_day_type = _classify_day_type(target_index[0], target_is_holiday)

        pred_df = pd.DataFrame(index=target_index)
        pred_df.index.name = "timestamp"
        pred_df["issue_timestamp"] = issue_ts
        pred_df["actual_mw"] = df.loc[target_index, TARGET_COL].to_numpy(dtype="float64")
        pred_df["demand_mw_raw"] = df.loc[target_index, "demand_mw_raw"].to_numpy(dtype="float64")
        pred_df["is_demand_imputed"] = df.loc[target_index, "is_demand_imputed"].to_numpy(dtype=bool)
        pred_df["is_observed"] = ~pred_df["is_demand_imputed"]
        pred_df["is_holiday"] = df.loc[target_index, "is_holiday"].to_numpy(dtype="int64")
        pred_df["day_type"] = target_day_type
        pred_df["temperature_c"] = df.loc[target_index, "temperature_c"].to_numpy(dtype="float64")

        pred_df["naive_persistence"] = predict_naive_persistence(history_df, target_index)
        pred_df["prev_day_same_hour"] = predict_prev_day_same_hour(history_df, target_index)
        pred_df["prev_week_same_hour"] = predict_prev_week_same_hour(history_df, target_index)
        pred_df["seasonal_naive_daytype"] = predict_seasonal_naive_daytype(
            history_df, target_index, target_is_holiday=target_is_holiday
        )
        pred_df["seasonal_naive_4wk_avg"] = predict_seasonal_naive_4wk_avg(history_df, target_index)
        chunks.append(pred_df)

    out = pd.concat(chunks, axis=0)
    assert out.index.is_monotonic_increasing
    assert not out.index.duplicated().any()
    return out


def _compute_group_metrics(
    eval_df: pd.DataFrame,
    group_col: pd.Series,
    model_cols: tuple[str, ...],
) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for grp_val, grp in eval_df.groupby(group_col, observed=False):
        key = str(grp_val)
        out[key] = {
            col: compute_regression_metrics(grp["actual_mw"], grp[col]) for col in model_cols
        }
    return out


def run_phase03_baselines(
    clean_path: Path | None = None,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run full Phase 03 baseline benchmarking, issue-time simulation, and plotting."""
    from src.utils.visualization import generate_phase03_figures

    df = load_validated_demand(path=clean_path or CLEAN_DEMAND_PARQUET_PATH)
    preds_primary = generate_day_ahead_baseline_forecasts(
        df=df, start_ts=TEST_START, issue_hour=issue_hour
    )
    preds_market = generate_day_ahead_baseline_forecasts(
        df=df, start_ts=TEST_START, issue_hour=MARKET_ISSUE_HOUR
    )

    leaderboard_primary = evaluate_predictions_table(
        preds_primary, model_cols=BASELINE_MODEL_COLS
    )
    leaderboard_market = evaluate_predictions_table(
        preds_market, model_cols=BASELINE_MODEL_COLS
    )
    hourly_metrics = compute_hourly_error_breakdown(
        preds_primary, model_cols=BASELINE_MODEL_COLS
    )

    eval_obs = preds_primary.loc[preds_primary["is_observed"]].copy()
    by_day_type = _compute_group_metrics(
        eval_obs, eval_obs["day_type"], BASELINE_MODEL_COLS
    )
    by_month = _compute_group_metrics(
        eval_obs, eval_obs.index.month, BASELINE_MODEL_COLS
    )

    best_model = str(leaderboard_primary.index[0])
    second_model = str(leaderboard_primary.index[1])
    best_row = leaderboard_primary.loc[best_model].to_dict()

    report_payload: dict[str, Any] = {
        "pipeline_phase": "Phase 03 — Baseline Forecasting",
        "holdout_start": preds_primary.index.min().isoformat(),
        "holdout_end": preds_primary.index.max().isoformat(),
        "issued_forecast_hours": int(len(preds_primary)),
        "evaluated_observed_hours": int(len(eval_obs)),
        "excluded_imputed_hours": int((~preds_primary["is_observed"]).sum()),
        "primary_issue_hour": int(issue_hour),
        "market_sensitivity_issue_hour": int(MARKET_ISSUE_HOUR),
        "best_baseline": best_model,
        "best_baseline_display_name": MODEL_DISPLAY_NAMES[best_model],
        "best_baseline_metrics": best_row,
        "runner_up_baseline": second_model,
        "leaderboard_primary_issue_hour": leaderboard_primary.to_dict(orient="index"),
        "leaderboard_market_issue_hour": leaderboard_market.to_dict(orient="index"),
        "metrics_by_day_type_primary": by_day_type,
        "metrics_by_month_primary": by_month,
    }

    output_paths: dict[str, str] = {}
    figure_paths: dict[str, str] = {}
    if write_outputs:
        dirs = resolve_output_dirs(artifacts_dir=artifacts_dir, figures_dir=figures_dir)
        fig_dir = dirs["figures"]
        processed_dir = dirs["processed"]
        reports_dir = dirs["experiments"]
        processed_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)

        preds_parquet = processed_dir / "phase03_baseline_predictions_2025.parquet"
        preds_primary.to_parquet(preds_parquet)
        output_paths["predictions_parquet"] = str(preds_parquet)

        comp_csv = reports_dir / "phase03_baseline_comparison.csv"
        leaderboard_primary.to_csv(comp_csv)
        output_paths["comparison_csv"] = str(comp_csv)

        market_csv = reports_dir / "phase03_baseline_market_cutoff_comparison.csv"
        leaderboard_market.to_csv(market_csv)
        output_paths["market_comparison_csv"] = str(market_csv)

        hourly_csv = reports_dir / "phase03_baseline_hourly_metrics.csv"
        hourly_metrics.to_csv(hourly_csv, index=False)
        output_paths["hourly_metrics_csv"] = str(hourly_csv)

        metrics_json = reports_dir / "phase03_baseline_metrics.json"
        metrics_json.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
        output_paths["metrics_json"] = str(metrics_json)

        figure_paths = generate_phase03_figures(
            preds_primary=preds_primary,
            leaderboard_primary=leaderboard_primary,
            leaderboard_market=leaderboard_market,
            hourly_metrics=hourly_metrics,
            figures_dir=fig_dir,
        )

    return {
        "predictions_primary": preds_primary,
        "predictions_market": preds_market,
        "leaderboard_primary": leaderboard_primary,
        "leaderboard_market": leaderboard_market,
        "hourly_metrics": hourly_metrics,
        "report_payload": report_payload,
        "output_paths": output_paths,
        "figure_paths": figure_paths,
    }
