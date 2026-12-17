"""Safe read/query service over persisted day-ahead forecast outputs (no path exposure)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FORECASTS_DIR

from backend.app.schemas import (
    ForecastHistoryItem,
    ForecastHistoryListResponse,
    ForecastResponse,
    ForecastSummary,
    HourlyPrediction,
)
from backend.app.services.analytics import ALGORITHM_FAMILY_MAP, DISPLAY_NAME_MAP

SAFE_FORECAST_ID_RE = re.compile(r"^forecast_\d{4}-\d{2}-\d{2}(?:_[a-zA-Z0-9_-]{1,64})?$")


def _infer_model_id(meta: dict[str, Any]) -> str:
    m_meta = meta.get("model", {})
    if m_meta.get("model_id"):
        return str(m_meta["model_id"])
    ver = str(m_meta.get("model_version", ""))
    if "trial24" in ver:
        return "tuned_gbr_trial24"
    for known_id in ALGORITHM_FAMILY_MAP:
        if known_id in ver:
            return known_id
    return "tuned_gbr_trial24"


def _meta_to_summary_and_item(
    forecast_id: str, meta: dict[str, Any], df: pd.DataFrame
) -> tuple[ForecastHistoryItem, ForecastSummary]:
    fs = meta.get("forecast_summary", {})
    model_id = _infer_model_id(meta)
    model_meta = meta.get("model", {})

    peak_h = int(fs.get("peak_hour", int(df.loc[df["predicted_demand_mw"].idxmax(), "hour"])))
    trough_h = int(fs.get("trough_hour", int(df.loc[df["predicted_demand_mw"].idxmin(), "hour"])))
    peak_rows = df.loc[df["hour"].astype(int) == peak_h, "timestamp"]
    trough_rows = df.loc[df["hour"].astype(int) == trough_h, "timestamp"]
    peak_ts = str(peak_rows.iloc[0]) if not peak_rows.empty else ""
    trough_ts = str(trough_rows.iloc[0]) if not trough_rows.empty else ""

    summary = ForecastSummary(
        status=str(fs.get("status", "PASS")),
        n_hours=int(fs.get("n_hours", len(df))),
        forecast_date=str(meta["forecast_date"]),
        min_mw=float(fs.get("min_mw", df["predicted_demand_mw"].min())),
        mean_mw=float(fs.get("mean_mw", df["predicted_demand_mw"].mean())),
        max_mw=float(fs.get("max_mw", df["predicted_demand_mw"].max())),
        peak_hour=peak_h,
        peak_timestamp=peak_ts,
        trough_hour=trough_h,
        trough_timestamp=trough_ts,
        total_energy_mwh=float(fs.get("total_energy_mwh", df["predicted_demand_mw"].sum())),
    )

    item = ForecastHistoryItem(
        forecast_id=forecast_id,
        forecast_date=str(meta["forecast_date"]),
        model_id=model_id,
        model_display_name=DISPLAY_NAME_MAP.get(model_id, model_id),
        model_version=str(model_meta.get("model_version", model_id)),
        issue_hour=int(meta.get("issue_hour", 23)),
        issue_timestamp=str(meta.get("issue_timestamp", "")),
        generated_at_utc=str(meta.get("generated_at_utc", "")),
        total_energy_mwh=summary.total_energy_mwh,
        mean_mw=summary.mean_mw,
        max_mw=summary.max_mw,
        min_mw=summary.min_mw,
        peak_hour=summary.peak_hour,
        peak_timestamp=summary.peak_timestamp,
    )
    return item, summary


def list_forecast_history(forecasts_dir: Path | None = None) -> ForecastHistoryListResponse:
    """List saved forecast metadata runs sorted newest first without exposing filesystem paths."""
    base_dir = Path(forecasts_dir) if forecasts_dir is not None else FORECASTS_DIR
    if not base_dir.exists():
        return ForecastHistoryListResponse(total=0, items=[])

    items: list[ForecastHistoryItem] = []
    for meta_path in sorted(base_dir.glob("forecast_*_metadata.json")):
        forecast_id = meta_path.name[: -len("_metadata.json")]
        if not SAFE_FORECAST_ID_RE.match(forecast_id):
            continue
        csv_path = base_dir / f"{forecast_id}.csv"
        if not csv_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            df = pd.read_csv(csv_path)
            if len(df) != 24:
                continue
            item, _ = _meta_to_summary_and_item(forecast_id, meta, df)
            items.append(item)
        except Exception:
            continue

    items.sort(key=lambda r: (r.generated_at_utc, r.forecast_date, r.forecast_id), reverse=True)
    return ForecastHistoryListResponse(total=len(items), items=items)


def get_forecast_detail(forecast_id: str, forecasts_dir: Path | None = None) -> ForecastResponse:
    """Load one saved forecast run by safe ``forecast_id`` without leaking file paths."""
    if not SAFE_FORECAST_ID_RE.match(forecast_id):
        raise ValueError(f"Invalid forecast identifier format: {forecast_id!r}")

    base_dir = Path(forecasts_dir) if forecasts_dir is not None else FORECASTS_DIR
    meta_path = base_dir / f"{forecast_id}_metadata.json"
    csv_path = base_dir / f"{forecast_id}.csv"
    if not meta_path.exists() or not csv_path.exists():
        raise FileNotFoundError(f"Forecast '{forecast_id}' not found.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path)
    item, summary = _meta_to_summary_and_item(forecast_id, meta, df)
    model_meta = meta.get("model", {})
    input_meta = meta.get("input_data", {})

    predictions = [
        HourlyPrediction(
            timestamp=str(row["timestamp"]),
            forecast_date=str(row["forecast_date"]),
            hour=int(row["hour"]),
            forecast_horizon_h=int(row["forecast_horizon_h"]),
            predicted_demand_mw=float(row["predicted_demand_mw"]),
            causal_level_mw=float(row["causal_level_mw"]),
            is_holiday=int(row["is_holiday"]),
        )
        for row in df.to_dict(orient="records")
    ]

    return ForecastResponse(
        forecast_id=item.forecast_id,
        forecast_date=item.forecast_date,
        issue_hour=item.issue_hour,
        issue_hour_matches_training=bool(meta.get("issue_hour_matches_training", True)),
        issue_timestamp=item.issue_timestamp,
        timezone=str(meta.get("timezone", "Asia/Kolkata")),
        generated_at_utc=item.generated_at_utc,
        model_id=item.model_id,
        model_display_name=item.model_display_name,
        model_version=item.model_version,
        algorithm_family=str(model_meta.get("algorithm_family") or ALGORITHM_FAMILY_MAP.get(item.model_id, "Model")),
        target_mode=str(model_meta.get("target_mode") or "ratio"),
        causal_level_mw=float(df["causal_level_mw"].iloc[0]),
        imputed_hours_in_history=int(input_meta.get("imputed_hours_in_history", 0)),
        history_rows_used=int(input_meta.get("history_rows_used", 0)),
        history_start=str(input_meta.get("history_start", "")),
        history_end=str(input_meta.get("history_end", "")),
        summary=summary,
        predictions=predictions,
    )
