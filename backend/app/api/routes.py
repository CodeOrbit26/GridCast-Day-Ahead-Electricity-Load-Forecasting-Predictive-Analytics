"""REST endpoints for Day-Ahead Load Forecaster health, models, metrics, forecasts, and error analysis."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from src.config import EXPERIMENTS_DIR, TIMEZONE
from src.forecasting.pipeline import ForecastingError

from backend.app.schemas import (
    ErrorAnalysisResponse,
    ForecastHistoryListResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    MetricsResponse,
    ModelsResponse,
)
from backend.app.security import (
    FORECAST_RATE_LIMITER,
    INFERENCE_SEMAPHORE,
    extract_client_ip,
    sanitize_error_detail,
)
from backend.app.services.analytics import build_metrics_response, get_error_analysis
from backend.app.services.forecaster import run_day_ahead_forecast_service
from backend.app.services.history import get_forecast_detail, list_forecast_history
from backend.app.services.model_registry import ARTIFACT_CATALOG, DEFAULT_MODEL_ID, MODEL_REGISTRY

router = APIRouter(prefix="/api", tags=["day-ahead-load-forecaster"])


@lru_cache(maxsize=1)
def _get_dataset_health_meta() -> dict[str, object]:
    summary = json.loads((EXPERIMENTS_DIR / "phase01_dataset_summary.json").read_text(encoding="utf-8"))
    return {
        "rows": int(summary["clean_rows"]),
        "start": str(summary["start_timestamp"]),
        "end": str(summary["end_timestamp"]),
    }


@router.get("/health", response_model=HealthResponse, summary="Service & model readiness probe")
def get_health() -> HealthResponse:
    ds = _get_dataset_health_meta()
    default_loaded = MODEL_REGISTRY.is_loaded(DEFAULT_MODEL_ID)
    return HealthResponse(
        status="ok" if default_loaded else "degraded",
        api_version="1.0.0",
        default_model_id=DEFAULT_MODEL_ID,
        default_model_loaded=default_loaded,
        inferable_models_count=len(MODEL_REGISTRY.get_inferable_ids()),
        total_artifacts_count=len(ARTIFACT_CATALOG),
        dataset_rows=int(ds["rows"]),  # type: ignore[arg-type]
        history_start=str(ds["start"]),
        history_end=str(ds["end"]),
        timezone=TIMEZONE,
    )


@router.get("/models", response_model=ModelsResponse, summary="List persisted ML models and metadata")
def get_models() -> ModelsResponse:
    return MODEL_REGISTRY.list_models_response()


@router.get("/metrics", response_model=MetricsResponse, summary="Verified 2024 CV & 2025 Holdout model benchmarks")
def get_metrics() -> MetricsResponse:
    return build_metrics_response(inferable_ids=MODEL_REGISTRY.get_inferable_ids())


@router.post("/forecast", response_model=ForecastResponse, summary="Generate leakage-safe 24-hour load forecast")
def post_forecast(payload: ForecastRequest, request: Request) -> ForecastResponse:
    client_ip = extract_client_ip(request)
    FORECAST_RATE_LIMITER.check_or_raise(client_ip)

    if payload.model_id not in MODEL_REGISTRY.get_inferable_ids():
        raise HTTPException(
            status_code=400,
            detail=f"Model '{payload.model_id}' is unavailable for live inference. Select one of {sorted(MODEL_REGISTRY.get_inferable_ids())}.",
        )
    acquired = INFERENCE_SEMAPHORE.acquire(blocking=True, timeout=5.0)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="Inference worker pool is currently busy. Please retry shortly.",
            headers={"Retry-After": "3"},
        )
    try:
        return run_day_ahead_forecast_service(payload, registry=MODEL_REGISTRY, write_outputs=True)
    except ForecastingError as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_detail(str(exc))) from exc
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_detail(str(exc))) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Requested model or dataset resource is unavailable.") from exc
    finally:
        INFERENCE_SEMAPHORE.release()


@router.get("/forecast/history", response_model=ForecastHistoryListResponse, summary="List saved day-ahead forecasts")
def get_forecast_history() -> ForecastHistoryListResponse:
    return list_forecast_history()


@router.get(
    "/forecast/history/{forecast_id}",
    response_model=ForecastResponse,
    summary="Retrieve a specific saved forecast with hourly curve",
)
def get_forecast_history_item(forecast_id: str) -> ForecastResponse:
    try:
        return get_forecast_detail(forecast_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_detail(str(exc))) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Forecast '{forecast_id}' not found.") from exc


@router.get("/analysis/errors", response_model=ErrorAnalysisResponse, summary="Verified diagnostic error breakdowns")
def get_analysis_errors(
    dataset: Literal["cv2024", "test2025"] = Query(
        default="cv2024",
        description="Diagnostic dataset slice: 2024 expanding CV ('cv2024') or untouched 2025 holdout ('test2025').",
    ),
) -> ErrorAnalysisResponse:
    return get_error_analysis(dataset=dataset)
