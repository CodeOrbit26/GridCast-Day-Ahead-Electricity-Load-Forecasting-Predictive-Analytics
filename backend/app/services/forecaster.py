"""Leakage-free operational forecasting service delegating directly to src/ ML pipelines."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_ISSUE_HOUR, FORECASTS_DIR, RAW_DEMAND_PATH, TIMEZONE
from src.forecasting.pipeline import (
    generate_operational_features,
    ingest_and_validate_history,
    parse_target_date,
    validate_forecast_output,
)

from backend.app.schemas import ForecastRequest, ForecastResponse, ForecastSummary, HourlyPrediction
from backend.app.services.model_registry import MODEL_REGISTRY, ModelRegistry

MAX_SAVED_FORECASTS = 60


def _prune_old_forecasts(out_dir: Path, keep_limit: int = MAX_SAVED_FORECASTS) -> None:
    """Keep disk usage bounded on hosted containers by retaining newest forecast pairs."""
    meta_files = sorted(
        out_dir.glob("forecast_*_metadata.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale_meta in meta_files[keep_limit:]:
        stem = stale_meta.name[: -len("_metadata.json")]
        stale_csv = out_dir / f"{stem}.csv"
        stale_meta.unlink(missing_ok=True)
        stale_csv.unlink(missing_ok=True)


def run_day_ahead_forecast_service(
    req: ForecastRequest,
    *,
    registry: ModelRegistry = MODEL_REGISTRY,
    input_path: Path | None = None,
    forecasts_dir: Path | None = None,
    write_outputs: bool = True,
) -> ForecastResponse:
    """Execute leakage-safe 24-hour forecast using existing src ML functions and registered model."""
    target_day = parse_target_date(req.forecast_date, timezone=TIMEZONE)
    clean_pre_df, ingest_meta = ingest_and_validate_history(
        input_path=input_path or RAW_DEMAND_PATH,
        target_day=target_day,
        issue_hour=req.issue_hour,
    )

    holiday_dates = set(ingest_meta["holiday_dates"])
    if req.is_holiday:
        holiday_dates.add(target_day.date())

    X, target_index, issue_ts = generate_operational_features(
        clean_pre_issue_df=clean_pre_df,
        target_day=target_day,
        holiday_dates=holiday_dates,
        issue_hour=req.issue_hour,
    )

    pred_mw, loaded = registry.predict_mw(req.model_id, X)
    model_meta = loaded["meta"]
    model_version = str(loaded["model_version"])
    causal_level = X["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")
    generated_at_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()

    forecast_df = pd.DataFrame(
        {
            "timestamp": target_index,
            "forecast_date": target_day.strftime("%Y-%m-%d"),
            "hour": target_index.hour.astype(int),
            "forecast_horizon_h": X["forecast_horizon_h"].to_numpy(dtype=int),
            "issue_timestamp": issue_ts.isoformat(),
            "predicted_demand_mw": np.round(pred_mw, 3),
            "causal_level_mw": np.round(causal_level, 3),
            "is_holiday": X["is_holiday"].to_numpy(dtype=int),
            "model_version": model_version,
            "generated_at_utc": generated_at_utc,
        }
    )

    output_validation = validate_forecast_output(forecast_df, target_day=target_day)

    date_slug = target_day.strftime("%Y-%m-%d")
    forecast_id = f"forecast_{date_slug}_{req.model_id}"

    peak_h = int(output_validation["peak_hour"])
    trough_h = int(output_validation["trough_hour"])
    peak_ts = forecast_df.loc[forecast_df["hour"] == peak_h, "timestamp"].iloc[0].isoformat()
    trough_ts = forecast_df.loc[forecast_df["hour"] == trough_h, "timestamp"].iloc[0].isoformat()

    summary = ForecastSummary(
        status=str(output_validation["status"]),
        n_hours=24,
        forecast_date=date_slug,
        min_mw=float(output_validation["min_mw"]),
        mean_mw=float(output_validation["mean_mw"]),
        max_mw=float(output_validation["max_mw"]),
        peak_hour=peak_h,
        peak_timestamp=peak_ts,
        trough_hour=trough_h,
        trough_timestamp=trough_ts,
        total_energy_mwh=float(output_validation["total_energy_mwh"]),
    )

    if write_outputs:
        out_dir = Path(forecasts_dir) if forecasts_dir is not None else FORECASTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_out = out_dir / f"{forecast_id}.csv"
        meta_out = out_dir / f"{forecast_id}_metadata.json"

        df_save = forecast_df.copy()
        df_save["timestamp"] = df_save["timestamp"].astype(str)
        df_save.to_csv(csv_out, index=False)

        metadata_payload: dict[str, Any] = {
            "forecast_id": forecast_id,
            "forecast_date": date_slug,
            "issue_hour": int(req.issue_hour),
            "issue_hour_matches_training": bool(req.issue_hour == DEFAULT_ISSUE_HOUR),
            "issue_timestamp": issue_ts.isoformat(),
            "timezone": TIMEZONE,
            "generated_at_utc": generated_at_utc,
            "model": {
                "model_id": req.model_id,
                "model_version": model_version,
                "algorithm_family": model_meta.algorithm_family,
                "target_mode": loaded["target_mode"],
            },
            "input_data": {
                "history_rows_used": int(len(clean_pre_df)),
                "history_start": clean_pre_df.index.min().isoformat(),
                "history_end": clean_pre_df.index.max().isoformat(),
                "imputed_hours_in_history": int(ingest_meta["imputed_hours_in_history"]),
            },
            "validation": {
                "input_status": ingest_meta["validation"]["status"],
                "output_status": output_validation["status"],
            },
            "forecast_summary": output_validation,
        }
        meta_out.write_text(json.dumps(metadata_payload, indent=2) + "\n", encoding="utf-8")
        _prune_old_forecasts(out_dir)

    predictions = [
        HourlyPrediction(
            timestamp=row["timestamp"].isoformat(),
            forecast_date=str(row["forecast_date"]),
            hour=int(row["hour"]),
            forecast_horizon_h=int(row["forecast_horizon_h"]),
            predicted_demand_mw=float(row["predicted_demand_mw"]),
            causal_level_mw=float(row["causal_level_mw"]),
            is_holiday=int(row["is_holiday"]),
        )
        for row in forecast_df.to_dict(orient="records")
    ]

    return ForecastResponse(
        forecast_id=forecast_id,
        forecast_date=date_slug,
        issue_hour=int(req.issue_hour),
        issue_hour_matches_training=bool(req.issue_hour == DEFAULT_ISSUE_HOUR),
        issue_timestamp=issue_ts.isoformat(),
        timezone=TIMEZONE,
        generated_at_utc=generated_at_utc,
        model_id=req.model_id,
        model_display_name=model_meta.display_name,
        model_version=model_version,
        algorithm_family=model_meta.algorithm_family,
        target_mode=loaded["target_mode"],
        causal_level_mw=round(float(causal_level[0]), 3),
        imputed_hours_in_history=int(ingest_meta["imputed_hours_in_history"]),
        history_rows_used=int(len(clean_pre_df)),
        history_start=clean_pre_df.index.min().isoformat(),
        history_end=clean_pre_df.index.max().isoformat(),
        summary=summary,
        predictions=predictions,
    )
