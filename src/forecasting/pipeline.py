"""Production day-ahead electricity load forecasting pipeline and CLI application."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.pipeline import build_day_ahead_features, extract_holiday_dates
from src.features.registry import MODEL_FEATURE_NAMES
from src.config import (
    APPROVED_MODEL_PATH,
    DEFAULT_ISSUE_HOUR,
    DEMAND_MAX_PLAUSIBLE_MW,
    DEMAND_MIN_EXCLUSIVE_MW,
    EXPECTED_FREQ,
    FORECASTS_DIR,
    LOGS_DIR,
    MIN_WARMUP_HOURS as CONFIG_MIN_WARMUP_HOURS,
    MODEL_VERSION as CONFIG_MODEL_VERSION,
    RAW_DEMAND_PATH,
    TARGET_COL,
    TIMEZONE,
)
from src.data.ingestion import compute_file_sha256, load_raw_demand
from src.models.estimators import reconstruct_mw_prediction
from src.utils.logging_utils import setup_forecast_logging
from src.data.validation import (
    apply_causal_cleaning,
    build_duplicate_report,
    build_timestamp_continuity_report,
    check_dst_anomalies,
    check_physical_plausibility,
)

MODEL_VERSION: str = CONFIG_MODEL_VERSION
DEFAULT_APPROVED_MODEL_PATH: Path = APPROVED_MODEL_PATH
DEFAULT_FORECASTS_DIR: Path = FORECASTS_DIR
DEFAULT_LOGS_DIR: Path = LOGS_DIR
MIN_WARMUP_HOURS: int = CONFIG_MIN_WARMUP_HOURS  # 30 days required by causal rolling/lag features


class ForecastingError(Exception):
    """Base error for operational forecasting pipeline failures."""


class DataValidationError(ForecastingError):
    """Raised when input data violates schema, timestamp, continuity, or physical constraints."""


class InsufficientHistoryError(ForecastingError):
    """Raised when input data lacks required historical window before the forecast issue origin."""


class ModelLoadError(ForecastingError):
    """Raised when the approved model artifact cannot be loaded or fails schema checks."""


class ForecastOutputError(ForecastingError):
    """Raised when generated predictions violate 24-hour completeness or physical plausibility."""


def parse_target_date(date_str: str, timezone: str = TIMEZONE) -> pd.Timestamp:
    """Parse ``YYYY-MM-DD`` strictly as midnight in ``timezone``."""
    try:
        parsed_date = dt.date.fromisoformat(date_str.strip())
    except Exception as exc:
        raise DataValidationError(
            f"Invalid target date '{date_str}'. Expected strict ISO format YYYY-MM-DD."
        ) from exc
    return pd.Timestamp(parsed_date.isoformat(), tz=timezone)


def validate_history_dataframe(
    raw_df: pd.DataFrame,
    ingestion_meta: dict[str, Any],
    target_day: pd.Timestamp | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    min_warmup_hours: int = MIN_WARMUP_HOURS,
    allow_timestamp_gaps: bool = False,
    allow_duplicates: bool = False,
) -> dict[str, Any]:
    """Validate ingested hourly load data and verify pre-issue historical coverage."""
    if raw_df.empty:
        raise DataValidationError("Input demand dataset contains 0 rows.")

    for col in ("temperature_c", "humidity_pct", "is_holiday"):
        if raw_df[col].isna().any():
            n_na = int(raw_df[col].isna().sum())
            raise DataValidationError(
                f"Required exogenous column '{col}' contains {n_na} missing value(s)."
            )

    dup_report = build_duplicate_report(raw_df, ingestion_meta)
    if not allow_duplicates and dup_report["status"] != "PASS":
        raise DataValidationError(
            f"Duplicate timestamps detected ({dup_report['duplicate_timestamp_excess_count']} extra row(s))."
        )

    dst_report = check_dst_anomalies(raw_df.index, timezone=TIMEZONE)
    if len(dst_report["observed_utc_offsets"]) > 1:
        raise DataValidationError(f"Multiple UTC offsets detected: {dst_report['observed_utc_offsets']}")

    phys_report = check_physical_plausibility(raw_df)
    if phys_report["status"] != "PASS":
        raise DataValidationError(f"Physical plausibility validation failed: {phys_report}")

    # When forecasting a specific day, validate continuity and warmup strictly up to issue_ts
    eval_df = raw_df
    issue_ts = None
    if target_day is not None:
        if not (0 <= issue_hour <= 23):
            raise DataValidationError(f"issue_hour must be within 0..23, got {issue_hour}.")
        issue_ts = (target_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)

        if raw_df.index.max() < issue_ts:
            raise InsufficientHistoryError(
                f"Insufficient recent history: latest available timestamp {raw_df.index.max().isoformat()} "
                f"precedes required forecast origin {issue_ts.isoformat()}."
            )

        required_start = issue_ts - pd.Timedelta(hours=min_warmup_hours)
        if raw_df.index.min() > required_start:
            raise InsufficientHistoryError(
                f"Insufficient historical warmup: earliest timestamp {raw_df.index.min().isoformat()} "
                f"must be <= {required_start.isoformat()} ({min_warmup_hours}h before forecast origin)."
            )

        eval_df = raw_df.loc[raw_df.index <= issue_ts]

    cont_report = build_timestamp_continuity_report(eval_df, freq=EXPECTED_FREQ)
    if not allow_timestamp_gaps and cont_report["status"] != "PASS":
        raise DataValidationError(
            f"Timestamp continuity check failed: {cont_report['missing_hourly_intervals_count']} "
            f"missing interval(s) inside history window."
        )

    # Check that pre-issue demand meets warmup count and has no recent >= 24h blackout
    n_non_null_demand = int(eval_df[TARGET_COL].notna().sum())
    if n_non_null_demand < min_warmup_hours:
        raise InsufficientHistoryError(
            f"Only {n_non_null_demand} observed non-null demand hours available pre-issue; "
            f"minimum {min_warmup_hours} required."
        )
    if target_day is not None and eval_df[TARGET_COL].iloc[-24:].isna().all():
        raise InsufficientHistoryError(
            f"All 24 demand hours immediately preceding issue_ts ({issue_ts.isoformat()}) are missing; "
            "refusing to extrapolate across a full-day telemetry outage."
        )

    return {
        "status": "PASS",
        "rows_validated": int(len(eval_df)),
        "issue_timestamp": issue_ts.isoformat() if issue_ts is not None else None,
        "continuity": cont_report,
        "duplicates": dup_report,
        "physical_plausibility": phys_report,
        "dst_check": {"observed_utc_offsets": dst_report["observed_utc_offsets"]},
    }


def ingest_and_validate_history(
    input_path: Path | None = None,
    target_day: pd.Timestamp | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    allow_timestamp_gaps: bool = False,
    allow_duplicates: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV/Parquet demand history, validate integrity, truncate pre-issue, and clean causally."""
    source_path = Path(input_path) if input_path is not None else RAW_DEMAND_PATH
    if not source_path.exists():
        raise DataValidationError(f"Input dataset not found: {source_path}")

    if source_path.suffix.lower() == ".parquet":
        sha = compute_file_sha256(source_path)
        df = pd.read_parquet(source_path)
        if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")
        if not isinstance(df.index, pd.DatetimeIndex):
            raise DataValidationError("Parquet file must contain a DatetimeIndex or 'timestamp' column.")
        if df.index.tz is None:
            df.index = df.index.tz_localize(TIMEZONE, ambiguous="raise", nonexistent="raise")
        else:
            df.index = df.index.tz_convert(TIMEZONE)
        df = df.sort_index(kind="mergesort")
        ingestion_meta = {
            "source_path": str(source_path),
            "sha256": sha,
            "file_size_bytes": int(source_path.stat().st_size),
            "raw_row_count": int(len(df)),
            "timezone": TIMEZONE,
            "exact_duplicate_rows_in_raw": int(df.duplicated().sum()),
        }
    else:
        try:
            df, ingestion_meta = load_raw_demand(path=source_path, timezone=TIMEZONE)
        except FileNotFoundError as exc:
            raise DataValidationError(str(exc)) from exc
        except ValueError as exc:
            raise DataValidationError(f"Input ingestion failed for {source_path}: {exc}") from exc

    validation_report = validate_history_dataframe(
        raw_df=df,
        ingestion_meta=ingestion_meta,
        target_day=target_day,
        issue_hour=issue_hour,
        allow_timestamp_gaps=allow_timestamp_gaps,
        allow_duplicates=allow_duplicates,
    )

    # Extract deterministic holiday calendar BEFORE isolating target pre-issue history
    holiday_dates = extract_holiday_dates(df)

    # Isolate strictly pre-issue historical observations to prevent future demand/weather leakage
    if target_day is not None:
        issue_ts = (target_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
        df_pre_issue = df.loc[df.index <= issue_ts].copy()
    else:
        df_pre_issue = df.copy()

    already_cleaned_cols = (
        "is_demand_imputed" in df_pre_issue.columns
        and "demand_mw_raw" in df_pre_issue.columns
        and not df_pre_issue[TARGET_COL].isna().any()
    )
    if already_cleaned_cols:
        clean_df = df_pre_issue.copy()
        cleaning_log: list[dict[str, Any]] = [
            {"step": "preserve_existing_causal_clean_flags", "count": int(clean_df["is_demand_imputed"].sum())}
        ]
    else:
        clean_df, cleaning_log = apply_causal_cleaning(df_pre_issue)

    metadata = {
        "ingestion": ingestion_meta,
        "validation": validation_report,
        "cleaning_log": cleaning_log,
        "imputed_hours_in_history": int(clean_df["is_demand_imputed"].sum()),
        "holiday_dates": holiday_dates,
    }
    return clean_df, metadata


def generate_operational_features(
    clean_pre_issue_df: pd.DataFrame,
    target_day: pd.Timestamp,
    holiday_dates: set[Any],
    issue_hour: int = DEFAULT_ISSUE_HOUR,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.Timestamp]:
    """Generate leakage-safe 24-hour day-ahead feature matrix for ``target_day``."""
    issue_ts = (target_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
    if clean_pre_issue_df.index.max() > issue_ts:
        clean_pre_issue_df = clean_pre_issue_df.loc[clean_pre_issue_df.index <= issue_ts].copy()

    target_index = pd.date_range(
        target_day,
        target_day + pd.Timedelta(hours=23),
        freq=EXPECTED_FREQ,
        tz=TIMEZONE,
        name="timestamp",
    )
    if len(target_index) != 24:
        raise ForecastOutputError(f"Expected 24 hourly target intervals, got {len(target_index)}.")

    X = build_day_ahead_features(
        history_df=clean_pre_issue_df,
        target_index=target_index,
        holiday_dates=holiday_dates,
        issue_hour=issue_hour,
        enforce_single_origin_cutoff=True,
    )

    if list(X.columns) != list(MODEL_FEATURE_NAMES):
        raise DataValidationError("Generated feature columns do not match frozen registry order.")
    if X.isna().any().any():
        bad_cols = X.columns[X.isna().any()].tolist()
        raise InsufficientHistoryError(
            f"Generated feature matrix contains NaNs (insufficient lag warmup) in columns: {bad_cols}"
        )
    if not np.isfinite(X.to_numpy(dtype="float64")).all():
        raise DataValidationError("Generated feature matrix contains non-finite values.")

    return X, target_index, issue_ts


def load_approved_model(model_path: Path | None = None) -> dict[str, Any]:
    """Load the frozen approved model bundle and validate integrity and metadata."""
    resolved = Path(model_path) if model_path is not None else DEFAULT_APPROVED_MODEL_PATH
    if not resolved.exists():
        raise ModelLoadError(f"Approved model artifact not found: {resolved}")

    model_sha256 = compute_file_sha256(resolved)
    try:
        bundle = joblib.load(resolved)
    except Exception as exc:
        raise ModelLoadError(f"Failed to deserialize model artifact {resolved}: {exc}") from exc

    if not isinstance(bundle, dict) or "estimator" not in bundle or "config" not in bundle:
        raise ModelLoadError("Model artifact must be a dict containing 'estimator', 'config', and 'feature_cols'.")

    feature_cols = list(bundle.get("feature_cols") or [])
    if feature_cols != list(MODEL_FEATURE_NAMES):
        raise ModelLoadError(
            f"Model feature schema mismatch (expected {len(MODEL_FEATURE_NAMES)} cols, got {len(feature_cols)})."
        )

    cfg = bundle["config"]
    target_mode = str(cfg.get("target_mode", "ratio"))
    if target_mode not in ("ratio", "raw_mw"):
        raise ModelLoadError(f"Unsupported model target_mode: {target_mode}")

    return {
        "estimator": bundle["estimator"],
        "config": cfg,
        "feature_cols": feature_cols,
        "target_mode": target_mode,
        "model_path": str(resolved),
        "model_sha256": model_sha256,
        "model_version": cfg.get("model_version", MODEL_VERSION),
    }


def validate_forecast_output(
    forecast_df: pd.DataFrame,
    target_day: pd.Timestamp,
) -> dict[str, Any]:
    """Verify exact 24-hour continuity, schema, finiteness, and physical bounds on output forecasts."""
    expected_cols = (
        "timestamp",
        "forecast_date",
        "hour",
        "forecast_horizon_h",
        "issue_timestamp",
        "predicted_demand_mw",
        "causal_level_mw",
        "is_holiday",
        "model_version",
        "generated_at_utc",
    )
    missing_cols = [c for c in expected_cols if c not in forecast_df.columns]
    if missing_cols:
        raise ForecastOutputError(f"Forecast output is missing required column(s): {missing_cols}")

    if len(forecast_df) != 24:
        raise ForecastOutputError(f"Day-ahead forecast must contain exactly 24 hours, got {len(forecast_df)}.")

    ts = pd.DatetimeIndex(forecast_df["timestamp"])
    if ts.tz is None:
        raise ForecastOutputError("Forecast timestamps must be timezone-aware.")
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        raise ForecastOutputError("Forecast timestamps must be strictly increasing and unique.")

    expected_start = target_day
    expected_end = target_day + pd.Timedelta(hours=23)
    if ts.min() != expected_start or ts.max() != expected_end:
        raise ForecastOutputError(
            f"Forecast timestamps must span {expected_start.isoformat()}..{expected_end.isoformat()}, "
            f"got {ts.min().isoformat()}..{ts.max().isoformat()}."
        )

    if list(forecast_df["hour"].astype(int)) != list(range(24)):
        raise ForecastOutputError("Forecast 'hour' column does not span exact 0..23 sequence.")

    preds = forecast_df["predicted_demand_mw"].to_numpy(dtype="float64")
    if not np.isfinite(preds).all():
        raise ForecastOutputError("Forecast contains NaN or infinite predicted_demand_mw values.")
    if np.any(preds <= DEMAND_MIN_EXCLUSIVE_MW) or np.any(preds > DEMAND_MAX_PLAUSIBLE_MW):
        raise ForecastOutputError(
            f"Forecast values outside physical grid bounds ({DEMAND_MIN_EXCLUSIVE_MW}..{DEMAND_MAX_PLAUSIBLE_MW} MW): "
            f"min={preds.min():.2f}, max={preds.max():.2f}."
        )

    peak_idx = int(np.argmax(preds))
    trough_idx = int(np.argmin(preds))
    return {
        "status": "PASS",
        "n_hours": 24,
        "forecast_date": target_day.strftime("%Y-%m-%d"),
        "min_mw": round(float(np.min(preds)), 3),
        "mean_mw": round(float(np.mean(preds)), 3),
        "max_mw": round(float(np.max(preds)), 3),
        "peak_hour": int(forecast_df["hour"].iloc[peak_idx]),
        "trough_hour": int(forecast_df["hour"].iloc[trough_idx]),
        "total_energy_mwh": round(float(np.sum(preds)), 2),
    }


def predict_day_ahead(
    forecast_date: str,
    input_path: Path | None = None,
    model_path: Path | None = None,
    output_path: Path | None = None,
    report_path: Path | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    mark_target_holiday: bool = False,
    holiday_dates_extra: set[Any] | None = None,
    log_path: Path | None = None,
    enable_stream_log: bool = True,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the full production day-ahead load forecast pipeline for ``forecast_date``."""
    resolved_log = Path(log_path) if log_path is not None else (DEFAULT_LOGS_DIR / "forecasting.log")
    logger = setup_forecast_logging(
        log_path=resolved_log if write_outputs else None,
        enable_stream=enable_stream_log,
    )

    logger.info("Starting day-ahead forecast pipeline | target_date=%s | issue_hour=%d", forecast_date, issue_hour)
    if issue_hour != DEFAULT_ISSUE_HOUR:
        logger.warning(
            "Requested issue_hour=%d differs from approved training cutoff (issue_hour=%d); horizon features shift out-of-distribution.",
            issue_hour,
            DEFAULT_ISSUE_HOUR,
        )

    target_day = parse_target_date(forecast_date, timezone=TIMEZONE)
    clean_pre_df, ingest_meta = ingest_and_validate_history(
        input_path=input_path,
        target_day=target_day,
        issue_hour=issue_hour,
    )
    logger.info(
        "Validated historical input (%d rows up to %s; imputed_hours=%d)",
        len(clean_pre_df),
        clean_pre_df.index.max().isoformat(),
        ingest_meta["imputed_hours_in_history"],
    )

    holiday_dates = set(ingest_meta["holiday_dates"])
    if mark_target_holiday:
        holiday_dates.add(target_day.date())
    if holiday_dates_extra:
        holiday_dates.update(holiday_dates_extra)

    X, target_index, issue_ts = generate_operational_features(
        clean_pre_issue_df=clean_pre_df,
        target_day=target_day,
        holiday_dates=holiday_dates,
        issue_hour=issue_hour,
    )
    logger.info("Constructed leakage-safe feature matrix shape=%s", X.shape)

    model_info = load_approved_model(model_path=model_path)
    logger.info("Loaded approved model version=%s (sha256=%s)", model_info["model_version"], model_info["model_sha256"][:12])

    raw_pred = model_info["estimator"].predict(X[model_info["feature_cols"]])
    causal_level = X["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")
    pred_mw = reconstruct_mw_prediction(
        raw_pred=raw_pred,
        target_mode=model_info["target_mode"],
        causal_level_mw=causal_level,
    )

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
            "model_version": model_info["model_version"],
            "generated_at_utc": generated_at_utc,
        }
    )

    output_validation = validate_forecast_output(forecast_df, target_day=target_day)
    logger.info(
        "Validated 24h forecast output: min=%.2f MW, mean=%.2f MW, max=%.2f MW (peak at %02d:00)",
        output_validation["min_mw"],
        output_validation["mean_mw"],
        output_validation["max_mw"],
        output_validation["peak_hour"],
    )

    date_slug = target_day.strftime("%Y-%m-%d")
    csv_out = Path(output_path) if output_path is not None else (DEFAULT_FORECASTS_DIR / f"forecast_{date_slug}.csv")
    meta_out = (
        Path(report_path)
        if report_path is not None
        else csv_out.with_name(f"{csv_out.stem}_metadata.json")
    )

    metadata_report: dict[str, Any] = {
        "forecast_date": date_slug,
        "issue_hour": int(issue_hour),
        "issue_hour_matches_training": bool(issue_hour == DEFAULT_ISSUE_HOUR),
        "issue_timestamp": issue_ts.isoformat(),
        "timezone": TIMEZONE,
        "generated_at_utc": generated_at_utc,
        "model": {
            "model_version": model_info["model_version"],
            "algorithm_family": model_info["config"].get("family"),
            "trial_id": model_info["config"].get("trial_id"),
            "target_mode": model_info["target_mode"],
            "params": model_info["config"].get("params"),
            "train_pool_range": model_info["config"].get("train_pool_range"),
            "cv_2024_metrics": model_info["config"].get("cv_metrics"),
            "artifact_path": model_info["model_path"],
            "sha256": model_info["model_sha256"],
        },
        "input_data": {
            "source_path": ingest_meta["ingestion"]["source_path"],
            "sha256": ingest_meta["ingestion"]["sha256"],
            "history_rows_used": int(len(clean_pre_df)),
            "history_start": clean_pre_df.index.min().isoformat(),
            "history_end": clean_pre_df.index.max().isoformat(),
            "imputed_hours_in_history": ingest_meta["imputed_hours_in_history"],
        },
        "validation": {
            "input_status": ingest_meta["validation"]["status"],
            "output_status": output_validation["status"],
        },
        "forecast_summary": output_validation,
        "outputs": {
            "forecast_csv": str(csv_out) if write_outputs else None,
            "metadata_json": str(meta_out) if write_outputs else None,
            "log_file": str(resolved_log) if write_outputs else None,
        },
    }

    if write_outputs:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        forecast_df.to_csv(csv_out, index=False)
        meta_out.write_text(json.dumps(metadata_report, indent=2), encoding="utf-8")
        logger.info("Saved forecast CSV -> %s and metadata report -> %s", csv_out, meta_out)

    return {
        "forecast_df": forecast_df,
        "metadata": metadata_report,
        "features": X,
    }


def build_cli_parser() -> argparse.ArgumentParser:
    """Create the production forecasting CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.forecasting",
        description="Production Day-Ahead Electricity Load Forecasting Application.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # predict command
    p_pred = sub.add_parser("predict", help="Generate validated 24-hour day-ahead forecast CSV & report.")
    p_pred.add_argument("--date", required=True, help="Target forecast date (YYYY-MM-DD).")
    p_pred.add_argument("--input", default=None, help="Historical hourly demand CSV/Parquet path.")
    p_pred.add_argument("--model", default=None, help="Approved .joblib model path.")
    p_pred.add_argument("--output", default=None, help="Destination forecast CSV path.")
    p_pred.add_argument("--issue-hour", type=int, default=DEFAULT_ISSUE_HOUR, help="Pre-day forecast cutoff hour (0..23, default 23).")
    p_pred.add_argument("--holiday", action="store_true", help="Explicitly flag target forecast date as a public holiday.")
    p_pred.add_argument(
        "--holiday-dates",
        default=None,
        help="Optional comma-separated known public holiday dates (YYYY-MM-DD,YYYY-MM-DD).",
    )
    p_pred.add_argument("--log-file", default=None, help="Optional log file path.")
    p_pred.add_argument("--quiet", action="store_true", help="Suppress stderr log output.")

    # validate command
    p_val = sub.add_parser("validate", help="Validate historical demand input integrity and continuity.")
    p_val.add_argument("--input", default=None, help="Historical hourly demand CSV/Parquet path.")
    p_val.add_argument("--date", default=None, help="Optional target date (YYYY-MM-DD) to verify history horizon & warmup.")
    p_val.add_argument("--issue-hour", type=int, default=DEFAULT_ISSUE_HOUR, help="Forecast issue cutoff hour (default 23).")

    # model-info command
    p_info = sub.add_parser("model-info", help="Display approved frozen model version, config, and SHA-256.")
    p_info.add_argument("--model", default=None, help="Approved .joblib model path.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success or non-zero on validation/runtime failure."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "predict":
            extra_hols = None
            if args.holiday_dates:
                try:
                    extra_hols = {
                        dt.date.fromisoformat(d.strip())
                        for d in args.holiday_dates.split(",")
                        if d.strip()
                    }
                except ValueError as exc:
                    raise DataValidationError(f"Invalid date in --holiday-dates: {exc}") from exc

            res = predict_day_ahead(
                forecast_date=args.date,
                input_path=Path(args.input) if args.input else None,
                model_path=Path(args.model) if args.model else None,
                output_path=Path(args.output) if args.output else None,
                issue_hour=args.issue_hour,
                mark_target_holiday=args.holiday,
                holiday_dates_extra=extra_hols,
                log_path=Path(args.log_file) if args.log_file else None,
                enable_stream_log=not args.quiet,
                write_outputs=True,
            )
            df = res["forecast_df"]
            meta = res["metadata"]
            print(f"Forecast Generated | Date={meta['forecast_date']} | Model={meta['model']['model_version']}")
            print(f"Saved CSV          : {meta['outputs']['forecast_csv']}")
            print(f"Metadata Report    : {meta['outputs']['metadata_json']}")
            print(f"Summary (MW)       : min={meta['forecast_summary']['min_mw']}, mean={meta['forecast_summary']['mean_mw']}, max={meta['forecast_summary']['max_mw']} (peak {meta['forecast_summary']['peak_hour']:02d}:00)")
            print(df[["timestamp", "hour", "predicted_demand_mw", "is_holiday"]].to_string(index=False))
            return 0

        if args.command == "validate":
            tday = parse_target_date(args.date) if args.date else None
            clean_df, meta = ingest_and_validate_history(
                input_path=Path(args.input) if args.input else None,
                target_day=tday,
                issue_hour=args.issue_hour,
            )
            payload = {
                "status": "PASS",
                "source_path": meta["ingestion"]["source_path"],
                "sha256": meta["ingestion"]["sha256"],
                "rows_validated": int(len(clean_df)),
                "date_range": [clean_df.index.min().isoformat(), clean_df.index.max().isoformat()],
                "imputed_hours_in_history": meta["imputed_hours_in_history"],
            }
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "model-info":
            info = load_approved_model(model_path=Path(args.model) if args.model else None)
            payload = {
                "model_version": info["model_version"],
                "model_path": info["model_path"],
                "sha256": info["model_sha256"],
                "target_mode": info["target_mode"],
                "feature_count": len(info["feature_cols"]),
                "config": info["config"],
            }
            print(json.dumps(payload, indent=2))
            return 0

    except ForecastingError as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
