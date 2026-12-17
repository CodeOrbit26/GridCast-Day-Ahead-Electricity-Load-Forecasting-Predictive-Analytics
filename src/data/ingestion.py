"""Raw electricity load dataset ingestion with strict timestamp and provenance checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    EXOGENOUS_COLS,
    RAW_DEMAND_PATH,
    REQUIRED_RAW_COLS,
    TARGET_COL,
    TIMESTAMP_COL,
    TIMEZONE,
)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def identify_core_columns(columns: list[str]) -> dict[str, Any]:
    """Verify and return canonical column roles from the raw schema."""
    missing = [col for col in REQUIRED_RAW_COLS if col not in columns]
    if missing:
        raise ValueError(f"Missing required columns in raw dataset: {missing}")

    extra = [col for col in columns if col not in REQUIRED_RAW_COLS]
    return {
        "timestamp_col": TIMESTAMP_COL,
        "target_col": TARGET_COL,
        "exogenous_cols": list(EXOGENOUS_COLS),
        "extra_cols": extra,
    }


def _parse_and_localize_timestamps(raw_ts: pd.Series, timezone: str) -> pd.DatetimeIndex:
    """Parse ISO-like timestamp strings strictly and localize to the target timezone."""
    try:
        parsed = pd.to_datetime(raw_ts, errors="raise", format="mixed")
    except Exception as exc:
        raise ValueError(f"Failed to parse timestamp column cleanly: {exc}") from exc

    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(f"Timestamp column contains {bad_count} NaT values after parsing.")

    idx = pd.DatetimeIndex(parsed, name=TIMESTAMP_COL)
    if idx.tz is None:
        # Local wall-clock time -> localize without shifting wall-clock hours
        idx = idx.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    else:
        idx = idx.tz_convert(timezone)
    return idx


def load_raw_demand(
    path: Path | None = None,
    timezone: str = TIMEZONE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw electricity demand CSV cleanly while preserving raw data untouched.

    Returns:
        df: DataFrame indexed by chronologically sorted timezone-aware ``timestamp``.
        metadata: Ingestion provenance, schema mapping, ordering, and file checksums.
    """
    source_path = Path(path) if path is not None else RAW_DEMAND_PATH
    if not source_path.exists():
        raise FileNotFoundError(f"Raw demand dataset not found: {source_path}")

    sha256_before = compute_file_sha256(source_path)
    file_size_bytes = source_path.stat().st_size

    raw_df = pd.read_csv(source_path)
    column_roles = identify_core_columns(list(raw_df.columns))

    exact_duplicate_rows = int(raw_df.duplicated(keep="first").sum())
    raw_dtypes = {col: str(dtype) for col, dtype in raw_df.dtypes.items()}

    ts_index = _parse_and_localize_timestamps(raw_df[TIMESTAMP_COL], timezone=timezone)
    df = raw_df.drop(columns=[TIMESTAMP_COL]).copy()
    df.index = ts_index

    was_already_sorted = bool(df.index.is_monotonic_increasing)
    out_of_order_count = int((df.index.to_series().diff().dropna() < pd.Timedelta(0)).sum())
    if not was_already_sorted:
        df = df.sort_index(kind="mergesort")

    # Enforce numeric types cleanly without coercing errors silently
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype("float64")
    df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="raise").astype("float64")
    df["humidity_pct"] = pd.to_numeric(df["humidity_pct"], errors="raise").astype("int64")
    df["is_holiday"] = pd.to_numeric(df["is_holiday"], errors="raise").astype("int64")

    metadata: dict[str, Any] = {
        "source_path": str(source_path),
        "file_size_bytes": int(file_size_bytes),
        "sha256": sha256_before,
        "raw_row_count": int(len(raw_df)),
        "raw_dtypes": raw_dtypes,
        "column_roles": column_roles,
        "timezone": timezone,
        "was_already_sorted": was_already_sorted,
        "out_of_order_transitions": out_of_order_count,
        "exact_duplicate_rows_in_raw": exact_duplicate_rows,
    }
    return df, metadata
