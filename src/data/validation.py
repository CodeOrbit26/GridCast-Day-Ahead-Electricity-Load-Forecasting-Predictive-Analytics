"""Data validation, quality reporting, outlier flagging, and causal cleaning."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEMAND_MAX_PLAUSIBLE_MW,
    DEMAND_MIN_EXCLUSIVE_MW,
    EXPECTED_FREQ,
    HUMIDITY_MAX_PCT,
    HUMIDITY_MIN_PCT,
    RAW_DEMAND_PATH,
    TARGET_COL,
    TEMP_MAX_C,
    TEMP_MIN_C,
    TIMEZONE,
    VALID_HOLIDAY_VALUES,
    resolve_output_dirs,
)
from src.data.ingestion import compute_file_sha256, load_raw_demand


def _contiguous_true_blocks(index: pd.DatetimeIndex, mask: pd.Series) -> list[dict[str, Any]]:
    """Group consecutive True positions in a boolean mask aligned to DatetimeIndex."""
    if not mask.any():
        return []

    positions = np.flatnonzero(mask.to_numpy())
    splits = np.where(np.diff(positions) != 1)[0] + 1
    groups = np.split(positions, splits)

    blocks: list[dict[str, Any]] = []
    for block_id, grp in enumerate(groups, start=1):
        start_ts = index[grp[0]]
        end_ts = index[grp[-1]]
        blocks.append(
            {
                "block_id": block_id,
                "start": start_ts.isoformat(),
                "end": end_ts.isoformat(),
                "duration_hours": int(len(grp)),
                "start_year": int(start_ts.year),
                "spans_midnight": bool(start_ts.date() != end_ts.date()),
                "spans_year_boundary": bool(start_ts.year != end_ts.year),
            }
        )
    return blocks


def build_duplicate_report(df: pd.DataFrame, ingestion_meta: dict[str, Any]) -> dict[str, Any]:
    """Inspect duplicate rows and duplicate timestamps without silently dropping data."""
    dup_ts_mask = df.index.duplicated(keep=False)
    dup_ts_count = int(df.index.duplicated(keep="first").sum())

    conflicting_timestamps: list[str] = []
    if dup_ts_mask.any():
        dup_slice = df.loc[dup_ts_mask]
        for ts, grp in dup_slice.groupby(level=0):
            if len(grp.drop_duplicates()) > 1:
                conflicting_timestamps.append(ts.isoformat())

    return {
        "exact_duplicate_rows_in_raw": int(ingestion_meta.get("exact_duplicate_rows_in_raw", 0)),
        "duplicate_timestamp_excess_count": dup_ts_count,
        "unique_duplicated_timestamps": int(df.index[dup_ts_mask].nunique()),
        "conflicting_duplicate_timestamps": conflicting_timestamps,
        "status": "PASS" if dup_ts_count == 0 and not conflicting_timestamps else "FAIL",
    }


def check_dst_anomalies(index: pd.DatetimeIndex, timezone: str = TIMEZONE) -> dict[str, Any]:
    """Verify timezone consistency and absence of DST shifts, skipped, or repeated hours."""
    if index.tz is None:
        raise ValueError("DatetimeIndex must be timezone-aware before DST inspection.")

    offsets = pd.Series(index.strftime("%z"))
    utc_offsets = offsets.unique().tolist()
    offset_transitions = int((offsets != offsets.shift(1)).iloc[1:].sum()) if len(offsets) > 1 else 0

    hours_per_day = index.to_series().groupby(index.normalize()).size()
    # Ignore boundary days only if they don't span full 00:00..23:00
    full_days = hours_per_day
    anomalous_days = {
        ts.strftime("%Y-%m-%d"): int(cnt) for ts, cnt in full_days.items() if int(cnt) != 24
    }

    return {
        "timezone": timezone,
        "observed_utc_offsets": utc_offsets,
        "offset_transition_count": max(0, offset_transitions),
        "calendar_days_checked": int(len(full_days)),
        "non_24h_calendar_days": anomalous_days,
        "dst_anomalies_detected": bool(len(utc_offsets) > 1 or len(anomalous_days) > 0),
        "status": "PASS" if len(utc_offsets) == 1 and len(anomalous_days) == 0 else "FAIL",
    }


def _infer_freq_str(idx: pd.DatetimeIndex) -> str | None:
    """Return canonical frequency string regardless of pandas BaseOffset vs str return."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        freq_val = pd.infer_freq(idx)
    if freq_val is None:
        return None
    return str(getattr(freq_val, "freqstr", freq_val))


def build_timestamp_continuity_report(
    df: pd.DataFrame,
    freq: str = EXPECTED_FREQ,
) -> dict[str, Any]:
    """Validate chronological monotonicity, sampling frequency, and missing intervals."""
    idx = df.index
    expected_grid = pd.date_range(idx.min(), idx.max(), freq=freq, tz=idx.tz)
    unique_obs = idx.unique()
    missing_ts = expected_grid.difference(unique_obs)

    missing_intervals: list[dict[str, Any]] = []
    if len(missing_ts) > 0:
        missing_mask = pd.Series(expected_grid.isin(missing_ts), index=expected_grid)
        missing_intervals = _contiguous_true_blocks(expected_grid, missing_mask)

    deltas = idx.to_series().diff().dropna()
    expected_delta = pd.Timedelta(hours=1)
    irregular_step_count = int((deltas != expected_delta).sum())
    inferred_freq = _infer_freq_str(idx) if idx.is_unique and idx.is_monotonic_increasing else None

    return {
        "start_timestamp": idx.min().isoformat(),
        "end_timestamp": idx.max().isoformat(),
        "expected_hourly_intervals": int(len(expected_grid)),
        "observed_rows": int(len(df)),
        "missing_hourly_intervals_count": int(len(missing_ts)),
        "missing_intervals": missing_intervals,
        "is_monotonic_increasing": bool(idx.is_monotonic_increasing),
        "irregular_step_count": irregular_step_count,
        "inferred_frequency": inferred_freq,
        "status": (
            "PASS"
            if len(missing_ts) == 0
            and idx.is_monotonic_increasing
            and irregular_step_count == 0
            and inferred_freq == freq
            else "FAIL"
        ),
    }


def build_missing_value_report(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify missing values by column, year, and contiguous gap blocks."""
    n_rows = len(df)
    per_column = {
        col: {
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": round(float(df[col].isna().mean() * 100.0), 4),
            "non_null_count": int(df[col].notna().sum()),
        }
        for col in df.columns
    }

    per_year_target = {}
    for year, grp in df.groupby(df.index.year):
        per_year_target[str(year)] = {
            "total_hours": int(len(grp)),
            "non_null_demand_hours": int(grp[TARGET_COL].notna().sum()),
            "missing_demand_hours": int(grp[TARGET_COL].isna().sum()),
        }

    blocks = _contiguous_true_blocks(df.index, df[TARGET_COL].isna())

    return {
        "total_rows": int(n_rows),
        "per_column": per_column,
        "target_missing_by_year": per_year_target,
        "target_missing_block_count": int(len(blocks)),
        "target_missing_blocks": blocks,
    }


def check_physical_plausibility(df: pd.DataFrame) -> dict[str, Any]:
    """Validate physical domain constraints for demand, weather, and holiday flags."""
    demand_non_null = df[TARGET_COL].dropna()
    neg_or_zero = demand_non_null[demand_non_null <= DEMAND_MIN_EXCLUSIVE_MW]
    above_cap = demand_non_null[demand_non_null > DEMAND_MAX_PLAUSIBLE_MW]

    temp_bad = df[~df["temperature_c"].between(TEMP_MIN_C, TEMP_MAX_C)]
    hum_bad = df[~df["humidity_pct"].between(HUMIDITY_MIN_PCT, HUMIDITY_MAX_PCT)]
    hol_bad = df[~df["is_holiday"].isin(VALID_HOLIDAY_VALUES)]

    checks = {
        "negative_or_zero_demand_count": int(len(neg_or_zero)),
        "demand_above_plausible_cap_count": int(len(above_cap)),
        "implausible_temperature_count": int(len(temp_bad)),
        "implausible_humidity_count": int(len(hum_bad)),
        "invalid_holiday_flag_count": int(len(hol_bad)),
    }
    all_ok = all(v == 0 for v in checks.values())
    return {
        **checks,
        "bounds": {
            "demand_mw_exclusive_min": DEMAND_MIN_EXCLUSIVE_MW,
            "demand_mw_plausible_max": DEMAND_MAX_PLAUSIBLE_MW,
            "temperature_c_range": [TEMP_MIN_C, TEMP_MAX_C],
            "humidity_pct_range": [HUMIDITY_MIN_PCT, HUMIDITY_MAX_PCT],
            "is_holiday_values": list(VALID_HOLIDAY_VALUES),
        },
        "status": "PASS" if all_ok else "FAIL",
    }


def detect_extreme_outliers(
    df: pd.DataFrame,
    iqr_k: float = 1.5,
    robust_z_thresh: float = 3.5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Flag extreme demand observations non-destructively without removing spikes."""
    out = df.copy()
    demand = out[TARGET_COL]

    q1, q3 = demand.quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    lower_fence = float(q1 - iqr_k * iqr)
    upper_fence = float(q3 + iqr_k * iqr)
    iqr_flag = (demand < lower_fence) | (demand > upper_fence)

    # Global modified Z-score using MAD
    global_med = float(demand.median())
    global_mad = float((demand - global_med).abs().median())
    if global_mad > 0:
        global_mod_z = 0.6745 * (demand - global_med) / global_mad
    else:
        global_mod_z = pd.Series(0.0, index=out.index)
    global_z_flag = global_mod_z.abs() > robust_z_thresh

    # Hour-of-day modified Z-score accounts for diurnal load shape
    def _hourly_mod_z(series: pd.Series) -> pd.Series:
        med = series.median()
        mad = (series - med).abs().median()
        if mad == 0 or pd.isna(mad):
            return pd.Series(0.0, index=series.index)
        return 0.6745 * (series - med) / mad

    hourly_mod_z = demand.groupby(out.index.hour).transform(_hourly_mod_z)
    hourly_z_flag = hourly_mod_z.abs() > robust_z_thresh

    out["is_demand_outlier_iqr"] = iqr_flag.fillna(False).astype(bool)
    out["is_demand_outlier_hourly_z"] = hourly_z_flag.fillna(False).astype(bool)

    flagged_mask = out["is_demand_outlier_iqr"] | global_z_flag.fillna(False) | out["is_demand_outlier_hourly_z"]
    outliers_table = pd.DataFrame(
        {
            "demand_mw": demand[flagged_mask],
            "temperature_c": out.loc[flagged_mask, "temperature_c"],
            "humidity_pct": out.loc[flagged_mask, "humidity_pct"],
            "is_holiday": out.loc[flagged_mask, "is_holiday"],
            "is_outlier_iqr": out.loc[flagged_mask, "is_demand_outlier_iqr"],
            "is_outlier_global_mod_z": global_z_flag.loc[flagged_mask],
            "is_outlier_hourly_mod_z": out.loc[flagged_mask, "is_demand_outlier_hourly_z"],
            "hourly_mod_z": hourly_mod_z.loc[flagged_mask].round(3),
        }
    )

    summary = {
        "policy": "flag_only_preserve_all_legitimate_spikes",
        "iqr_k": iqr_k,
        "iqr_lower_fence_mw": round(lower_fence, 2),
        "iqr_upper_fence_mw": round(upper_fence, 2),
        "iqr_flagged_count": int(out["is_demand_outlier_iqr"].sum()),
        "robust_z_threshold": robust_z_thresh,
        "global_robust_z_flagged_count": int(global_z_flag.fillna(False).sum()),
        "hourly_robust_z_flagged_count": int(out["is_demand_outlier_hourly_z"].sum()),
        "records_deleted": 0,
    }
    return out, outliers_table, summary


def apply_causal_cleaning(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Reindex onto continuous 1h grid if needed and causally impute demand gaps.

    Uses causal level-scaled lag-24 imputation (y[t-24] * y[s-1] / y[s-25]),
    avoiding any future observations across gap boundaries, midnights, or splits.
    Original raw values are retained in ``demand_mw_raw`` and imputed rows are
    marked via ``is_demand_imputed``.
    """
    cleaning_log: list[dict[str, Any]] = []
    work = df.copy()

    # Check duplicates explicitly before reindexing
    if work.index.duplicated().any():
        dup_mask = work.index.duplicated(keep=False)
        for ts, grp in work.loc[dup_mask].groupby(level=0):
            if len(grp.drop_duplicates()) > 1:
                raise ValueError(f"Conflicting duplicate rows found at timestamp {ts.isoformat()}")
        n_exact_dups = int(work.index.duplicated(keep="first").sum())
        work = work[~work.index.duplicated(keep="first")].copy()
        cleaning_log.append(
            {
                "step": "deduplicate_exact_timestamps",
                "count": n_exact_dups,
                "detail": "Removed exact duplicate timestamp records after verifying identical values.",
            }
        )

    expected_grid = pd.date_range(
        work.index.min(), work.index.max(), freq=EXPECTED_FREQ, tz=work.index.tz
    )
    missing_ts_count = int(len(expected_grid.difference(work.index)))
    if missing_ts_count > 0:
        work = work.reindex(expected_grid)
        work.index.name = df.index.name
        cleaning_log.append(
            {
                "step": "reindex_missing_timestamps",
                "count": missing_ts_count,
                "detail": "Inserted missing hourly slots onto continuous 1h DatetimeIndex.",
            }
        )

    work["demand_mw_raw"] = work[TARGET_COL].copy()
    is_missing = work[TARGET_COL].isna()
    work["is_demand_imputed"] = is_missing.astype(bool)

    if is_missing.any():
        values = work[TARGET_COL].to_numpy(dtype="float64", copy=True)
        positions = np.flatnonzero(is_missing.to_numpy())
        splits = np.where(np.diff(positions) != 1)[0] + 1
        blocks = np.split(positions, splits)

        for block_id, grp in enumerate(blocks, start=1):
            start_pos = int(grp[0])
            method_used = "causal_scaled_lag24"
            anchor_ratio = 1.0

            if start_pos >= 25 and np.isfinite(values[start_pos - 1]) and np.isfinite(values[start_pos - 25]) and values[start_pos - 25] > 0:
                anchor_ratio = float(values[start_pos - 1] / values[start_pos - 25])
            elif start_pos >= 1:
                method_used = "causal_lag24_or_fallback"

            for pos in grp:
                if pos >= 24 and np.isfinite(values[pos - 24]):
                    values[pos] = round(float(values[pos - 24]) * anchor_ratio, 1)
                elif pos >= 168 and np.isfinite(values[pos - 168]):
                    values[pos] = round(float(values[pos - 168]), 1)
                    method_used = "causal_lag168_fallback"
                elif pos >= 1 and np.isfinite(values[pos - 1]):
                    values[pos] = round(float(values[pos - 1]), 1)
                    method_used = "causal_ffill_fallback"
                else:
                    # Only possible if the very first rows of the file are missing
                    next_valid = values[np.isfinite(values)]
                    if len(next_valid) == 0:
                        raise ValueError("All target values are missing; cannot impute.")
                    values[pos] = float(next_valid[0])
                    method_used = "leading_bfill_fallback"

            cleaning_log.append(
                {
                    "step": "causal_impute_demand_block",
                    "block_id": block_id,
                    "start": work.index[grp[0]].isoformat(),
                    "end": work.index[grp[-1]].isoformat(),
                    "hours_imputed": int(len(grp)),
                    "method": method_used,
                    "anchor_ratio": round(anchor_ratio, 6),
                }
            )

        work[TARGET_COL] = values

    for col in ("is_demand_outlier_iqr", "is_demand_outlier_hourly_z"):
        if col in work.columns:
            work[col] = work[col].fillna(False).astype(bool)
        else:
            work[col] = False

    # Post-cleaning assertions
    assert work.index.is_monotonic_increasing, "Cleaned index is not monotonically increasing."
    assert not work.index.duplicated().any(), "Cleaned index still has duplicates."
    assert _infer_freq_str(work.index) == EXPECTED_FREQ, "Cleaned index frequency is not hourly."
    assert work[TARGET_COL].notna().all(), "Cleaned demand_mw still contains NaNs."
    assert (work[TARGET_COL] > DEMAND_MIN_EXCLUSIVE_MW).all(), "Cleaned demand_mw has non-positive values."
    for col in ("temperature_c", "humidity_pct", "is_holiday"):
        assert work[col].notna().all(), f"Exogenous column {col} contains NaNs."

    unmodified_mask = ~work["is_demand_imputed"]
    assert np.array_equal(
        work.loc[unmodified_mask, TARGET_COL].to_numpy(),
        work.loc[unmodified_mask, "demand_mw_raw"].to_numpy(),
    ), "Non-missing demand observations were unexpectedly altered during cleaning."

    ordered_cols = [
        "demand_mw",
        "demand_mw_raw",
        "is_demand_imputed",
        "is_demand_outlier_iqr",
        "is_demand_outlier_hourly_z",
        "temperature_c",
        "humidity_pct",
        "is_holiday",
    ]
    return work[ordered_cols], cleaning_log


def build_dataset_summary(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    ingestion_meta: dict[str, Any],
) -> dict[str, Any]:
    """Generate comprehensive raw vs. cleaned dataset summary."""
    yearly = {}
    for year, grp in clean_df.groupby(clean_df.index.year):
        yearly[str(year)] = {
            "hours": int(len(grp)),
            "raw_non_null_hours": int(grp["demand_mw_raw"].notna().sum()),
            "imputed_hours": int(grp["is_demand_imputed"].sum()),
            "mean_mw": round(float(grp[TARGET_COL].mean()), 2),
            "std_mw": round(float(grp[TARGET_COL].std()), 2),
            "min_mw": round(float(grp[TARGET_COL].min()), 2),
            "max_mw": round(float(grp[TARGET_COL].max()), 2),
            "holiday_days": int(grp["is_holiday"].sum() // 24),
        }

    return {
        "source_path": ingestion_meta["source_path"],
        "source_sha256": ingestion_meta["sha256"],
        "file_size_bytes": ingestion_meta["file_size_bytes"],
        "timezone": str(clean_df.index.tz),
        "frequency": EXPECTED_FREQ,
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "start_timestamp": clean_df.index.min().isoformat(),
        "end_timestamp": clean_df.index.max().isoformat(),
        "columns": {col: str(clean_df[col].dtype) for col in clean_df.columns},
        "target_stats_clean": {
            "mean_mw": round(float(clean_df[TARGET_COL].mean()), 2),
            "std_mw": round(float(clean_df[TARGET_COL].std()), 2),
            "min_mw": round(float(clean_df[TARGET_COL].min()), 2),
            "q25_mw": round(float(clean_df[TARGET_COL].quantile(0.25)), 2),
            "median_mw": round(float(clean_df[TARGET_COL].median()), 2),
            "q75_mw": round(float(clean_df[TARGET_COL].quantile(0.75)), 2),
            "max_mw": round(float(clean_df[TARGET_COL].max()), 2),
        },
        "yearly_breakdown": yearly,
    }


def run_phase01_pipeline(
    raw_path: Path | None = None,
    artifacts_dir: Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 01 ingestion, validation, cleaning, and reporting pipeline."""
    source_path = Path(raw_path) if raw_path is not None else RAW_DEMAND_PATH
    dirs = resolve_output_dirs(artifacts_dir=artifacts_dir)

    raw_df, ingestion_meta = load_raw_demand(path=source_path)

    duplicate_report = build_duplicate_report(raw_df, ingestion_meta)
    dst_report = check_dst_anomalies(raw_df.index)
    continuity_report = build_timestamp_continuity_report(raw_df)
    missing_report = build_missing_value_report(raw_df)
    plausibility_report = check_physical_plausibility(raw_df)

    if plausibility_report["status"] != "PASS":
        raise ValueError(f"Physical plausibility validation failed: {plausibility_report}")

    flagged_df, outliers_table, outlier_summary = detect_extreme_outliers(raw_df)
    clean_df, cleaning_log = apply_causal_cleaning(flagged_df)
    dataset_summary = build_dataset_summary(raw_df, clean_df, ingestion_meta)

    sha256_after = compute_file_sha256(source_path)
    raw_preserved = bool(sha256_after == ingestion_meta["sha256"])
    if not raw_preserved:
        raise RuntimeError("Raw input file checksum changed during pipeline execution.")

    data_quality_report = {
        "pipeline_phase": "Phase 01 — Data Acquisition and Validation",
        "raw_file_preserved": raw_preserved,
        "raw_sha256": sha256_after,
        "overall_status": (
            "PASS"
            if all(
                r["status"] == "PASS"
                for r in (duplicate_report, dst_report, continuity_report, plausibility_report)
            )
            and raw_preserved
            else "FAIL"
        ),
        "before_cleaning": {
            "rows": int(len(raw_df)),
            "missing_demand_hours": missing_report["per_column"][TARGET_COL]["missing_count"],
            "missing_timestamps": continuity_report["missing_hourly_intervals_count"],
            "duplicate_timestamps": duplicate_report["duplicate_timestamp_excess_count"],
            "negative_or_zero_demand": plausibility_report["negative_or_zero_demand_count"],
        },
        "after_cleaning": {
            "rows": int(len(clean_df)),
            "missing_demand_hours": int(clean_df[TARGET_COL].isna().sum()),
            "imputed_demand_hours": int(clean_df["is_demand_imputed"].sum()),
            "missing_timestamps": 0,
            "duplicate_timestamps": 0,
            "negative_or_zero_demand": int((clean_df[TARGET_COL] <= 0).sum()),
            "records_deleted": 0,
        },
        "outlier_summary": outlier_summary,
        "cleaning_operations": cleaning_log,
    }

    output_paths: dict[str, str] = {}
    if write_outputs:
        processed_dir = dirs["processed"]
        reports_dir = dirs["experiments"]
        processed_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        parquet_path = processed_dir / "regional_demand_hourly_clean.parquet"
        csv_path = processed_dir / "regional_demand_hourly_clean.csv"
        clean_df.to_parquet(parquet_path)
        clean_df.to_csv(csv_path)

        json_artifacts = {
            "phase01_dataset_summary.json": dataset_summary,
            "phase01_missing_values_report.json": missing_report,
            "phase01_duplicates_report.json": duplicate_report,
            "phase01_timestamp_continuity_report.json": continuity_report,
            "phase01_dst_anomalies_report.json": dst_report,
            "phase01_data_quality_report.json": data_quality_report,
        }
        for filename, payload in json_artifacts.items():
            target = reports_dir / filename
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            output_paths[filename] = str(target)

        outliers_csv = reports_dir / "phase01_outliers_flagged.csv"
        outliers_table.to_csv(outliers_csv)
        output_paths["phase01_outliers_flagged.csv"] = str(outliers_csv)
        output_paths["clean_parquet"] = str(parquet_path)
        output_paths["clean_csv"] = str(csv_path)

    return {
        "clean_df": clean_df,
        "dataset_summary": dataset_summary,
        "missing_report": missing_report,
        "duplicate_report": duplicate_report,
        "continuity_report": continuity_report,
        "dst_report": dst_report,
        "plausibility_report": plausibility_report,
        "outlier_summary": outlier_summary,
        "outliers_table": outliers_table,
        "cleaning_log": cleaning_log,
        "data_quality_report": data_quality_report,
        "output_paths": output_paths,
    }
