"""Strictly pre-issue external weather feature builders (no future realized weather)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_ISSUE_HOUR


def _issue_timestamp_for_target(
    target_ts: pd.Timestamp, issue_hour: int
) -> pd.Timestamp:
    return (target_ts.normalize() - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)


def build_pre_issue_weather_features(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
) -> pd.DataFrame:
    """Build weather features using ONLY observed weather <= forecast issue time.

    Explicitly avoids realized future weather observations on target calendar day D
    to enforce strict operational forecast availability (Phase 04 Restriction #4).
    """
    if not (0 <= issue_hour <= 23):
        raise ValueError(f"issue_hour must be in [0, 23], got {issue_hour}.")
    for col in ("temperature_c", "humidity_pct"):
        if col not in history_df.columns:
            raise ValueError(f"history_df missing weather column '{col}'.")

    temp = history_df["temperature_c"].astype("float64")
    hum = history_df["humidity_pct"].astype("float64")

    temp_roll24_mean = temp.rolling(24, min_periods=24).mean()
    temp_roll24_max = temp.rolling(24, min_periods=24).max()
    temp_roll24_min = temp.rolling(24, min_periods=24).min()
    hum_roll24_mean = hum.rolling(24, min_periods=24).mean()

    issue_idx = pd.DatetimeIndex(
        [_issue_timestamp_for_target(ts, issue_hour) for ts in target_index]
    )
    prev_day_lag_idx = pd.DatetimeIndex(
        [
            ts - pd.Timedelta(hours=24 if int(ts.hour) <= issue_hour else 48)
            for ts in target_index
        ]
    )

    def _lookup(series: pd.Series, idx: pd.DatetimeIndex) -> np.ndarray:
        return series.reindex(idx).to_numpy(dtype="float64")

    out = pd.DataFrame(index=target_index)
    out.index.name = "timestamp"

    out["temp_at_issue_c"] = _lookup(temp, issue_idx)
    out["humidity_at_issue_pct"] = _lookup(hum, issue_idx)

    out["temp_prev_day_same_hour_c"] = _lookup(temp, prev_day_lag_idx)
    out["humidity_prev_day_same_hour_pct"] = _lookup(hum, prev_day_lag_idx)
    out["temp_lag_168h_c"] = _lookup(temp, target_index - pd.Timedelta(hours=168))

    out["temp_issue_roll24_mean_c"] = _lookup(temp_roll24_mean, issue_idx)
    out["temp_issue_roll24_max_c"] = _lookup(temp_roll24_max, issue_idx)
    out["temp_issue_roll24_min_c"] = _lookup(temp_roll24_min, issue_idx)
    out["temp_issue_roll24_range_c"] = (
        out["temp_issue_roll24_max_c"] - out["temp_issue_roll24_min_c"]
    )
    out["temp_issue_24h_delta_c"] = out["temp_at_issue_c"] - _lookup(
        temp, issue_idx - pd.Timedelta(hours=24)
    )
    out["humidity_issue_roll24_mean_pct"] = _lookup(hum_roll24_mean, issue_idx)

    # Non-linear thermal proxies strictly from pre-issue temperatures
    out["cdh_prev_day_same_hour"] = np.clip(out["temp_prev_day_same_hour_c"] - 26.0, 0.0, None)
    out["hdd_prev_day_same_hour"] = np.clip(14.0 - out["temp_prev_day_same_hour_c"], 0.0, None)
    out["cdh_issue_roll24_mean"] = np.clip(out["temp_issue_roll24_mean_c"] - 26.0, 0.0, None)
    out["cdh_x_humidity_prev_day"] = (
        out["cdh_prev_day_same_hour"] * out["humidity_prev_day_same_hour_pct"]
    )

    assert (prev_day_lag_idx <= issue_idx).all(), "Weather lag crossed issue_ts!"
    return out
