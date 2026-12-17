"""Leakage-free historical load feature builders anchored at forecast issue time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.calendar import classify_day_type as _classify_day_type
from src.config import DEFAULT_ISSUE_HOUR, TARGET_COL


def _issue_timestamp_for_target(
    target_ts: pd.Timestamp, issue_hour: int
) -> pd.Timestamp:
    return (target_ts.normalize() - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)


def _safe_same_hour_lag_hours(target_hour: int, issue_hour: int) -> int:
    """Return minimum >=24h multiple ensuring (D - k, h) <= (D-1, issue_hour)."""
    return 24 if target_hour <= issue_hour else 48


def _compute_latest_same_daytype_series(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    target_is_holiday: pd.Series | np.ndarray,
    issue_hour: int,
) -> np.ndarray:
    """For each target row, find same-hour load from most recent complete matching day <= issue_ts."""
    demand = history_df[TARGET_COL]
    hol = history_df["is_holiday"]

    # Map each complete calendar day in history_df to its day-type and 24h demand vector
    day_starts = history_df.index[history_df.index.hour == 0]
    day_vectors: dict[pd.Timestamp, tuple[str, np.ndarray]] = {}
    for d in day_starts:
        d_end = d + pd.Timedelta(hours=23)
        if d_end in demand.index:
            vec = demand.loc[d:d_end].to_numpy(dtype="float64")
            if len(vec) == 24 and np.isfinite(vec).all():
                day_vectors[d] = (_classify_day_type(d, int(hol.loc[d])), vec)

    ordered_days = sorted(day_vectors.keys())
    # Track most recent matching day seen while scanning forward chronologically
    last_seen: dict[str, np.ndarray] = {}
    day_ptr = 0

    target_hol_arr = np.asarray(target_is_holiday, dtype="int64")
    result = np.full(len(target_index), np.nan, dtype="float64")

    # Group target rows by target calendar day for fast chronological lookup
    target_days = target_index.normalize()
    unique_days = pd.DatetimeIndex(pd.unique(target_days)).sort_values()

    day_pos_map: dict[pd.Timestamp, list[int]] = {}
    for pos, d in enumerate(target_days):
        day_pos_map.setdefault(d, []).append(pos)

    for td in unique_days:
        issue_ts = _issue_timestamp_for_target(td, issue_hour)
        max_complete_day = (issue_ts - pd.Timedelta(hours=23)).normalize()
        while day_ptr < len(ordered_days) and ordered_days[day_ptr] <= max_complete_day:
            d_key = ordered_days[day_ptr]
            regime, vec = day_vectors[d_key]
            last_seen[regime] = vec
            day_ptr += 1

        positions = day_pos_map[td]
        t_regime = _classify_day_type(td, int(target_hol_arr[positions[0]]))
        matched_vec = last_seen.get(t_regime)
        for pos in positions:
            hr = int(target_index[pos].hour)
            if matched_vec is not None:
                result[pos] = matched_vec[hr]
            else:
                fb_ts = target_index[pos] - pd.Timedelta(days=7)
                if fb_ts <= issue_ts and fb_ts in demand.index:
                    result[pos] = float(demand.loc[fb_ts])
    return result


def build_historical_load_features(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    target_is_holiday: pd.Series | np.ndarray,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
) -> pd.DataFrame:
    """Compute issue-time-guarded historical demand lags, rolling stats, and peaks.

    All demand lookups are explicitly restricted to timestamps ``<= issue_ts``
    where ``issue_ts = (D - 1 day) + issue_hour``.
    """
    if not (0 <= issue_hour <= 23):
        raise ValueError(f"issue_hour must be in [0, 23], got {issue_hour}.")
    if TARGET_COL not in history_df.columns or "is_holiday" not in history_df.columns:
        raise ValueError("history_df must contain 'demand_mw' and 'is_holiday'.")

    demand = history_df[TARGET_COL].astype("float64")
    hol = history_df["is_holiday"].astype("int64")

    # Precompute strictly causal issue-hour anchored rolling stats over history_df
    roll24_mean = demand.rolling(24, min_periods=24).mean()
    roll24_std = demand.rolling(24, min_periods=24).std()
    roll24_min = demand.rolling(24, min_periods=24).min()
    roll24_max = demand.rolling(24, min_periods=24).max()

    roll168_mean = demand.rolling(168, min_periods=168).mean()
    roll168_std = demand.rolling(168, min_periods=168).std()
    roll168_min = demand.rolling(168, min_periods=168).min()
    roll168_max = demand.rolling(168, min_periods=168).max()

    roll30d_peak = demand.rolling(720, min_periods=720).max()
    expanding_peak = demand.expanding(min_periods=1).max()

    # Align every target row to its D-1 forecast issue timestamp
    issue_idx = pd.DatetimeIndex(
        [_issue_timestamp_for_target(ts, issue_hour) for ts in target_index]
    )
    issue_minus_1h_idx = issue_idx - pd.Timedelta(hours=1)

    prev_day_lag_idx = pd.DatetimeIndex(
        [
            ts - pd.Timedelta(hours=_safe_same_hour_lag_hours(int(ts.hour), issue_hour))
            for ts in target_index
        ]
    )

    def _lookup(series: pd.Series, idx: pd.DatetimeIndex) -> np.ndarray:
        return series.reindex(idx).to_numpy(dtype="float64")

    out = pd.DataFrame(index=target_index)
    out.index.name = "timestamp"

    # Issue-origin latest observations (safe operational equivalent of previous-hour load)
    out["load_at_issue_mw"] = _lookup(demand, issue_idx)
    out["load_issue_minus_1h_mw"] = _lookup(demand, issue_minus_1h_idx)
    out["load_issue_1h_change_mw"] = out["load_at_issue_mw"] - out["load_issue_minus_1h_mw"]

    # Same-hour lags strictly <= issue_ts
    out["load_prev_day_same_hour_mw"] = _lookup(demand, prev_day_lag_idx)
    out["load_lag_48h_mw"] = _lookup(demand, target_index - pd.Timedelta(hours=48))
    out["load_lag_72h_mw"] = _lookup(demand, target_index - pd.Timedelta(hours=72))
    out["load_prev_week_same_hour_mw"] = _lookup(demand, target_index - pd.Timedelta(hours=168))
    out["load_lag_336h_mw"] = _lookup(demand, target_index - pd.Timedelta(hours=336))

    wk_lags = np.vstack(
        [
            _lookup(demand, target_index - pd.Timedelta(hours=168 * k))
            for k in range(1, 5)
        ]
    )
    out["load_same_hour_4wk_mean_mw"] = np.mean(wk_lags, axis=0)

    out["load_latest_same_daytype_mw"] = _compute_latest_same_daytype_series(
        history_df=history_df,
        target_index=target_index,
        target_is_holiday=target_is_holiday,
        issue_hour=issue_hour,
    )

    # Issue-anchored rolling stats & peaks
    out["load_issue_roll24_mean_mw"] = _lookup(roll24_mean, issue_idx)
    out["load_issue_roll24_std_mw"] = _lookup(roll24_std, issue_idx)
    out["load_issue_roll24_min_mw"] = _lookup(roll24_min, issue_idx)
    out["load_issue_roll24_max_mw"] = _lookup(roll24_max, issue_idx)

    out["load_issue_roll168_mean_mw"] = _lookup(roll168_mean, issue_idx)
    out["load_issue_roll168_std_mw"] = _lookup(roll168_std, issue_idx)
    out["load_issue_roll168_min_mw"] = _lookup(roll168_min, issue_idx)
    out["load_issue_roll168_max_mw"] = _lookup(roll168_max, issue_idx)

    out["load_issue_roll30d_peak_mw"] = _lookup(roll30d_peak, issue_idx)
    out["load_hist_expanding_peak_mw"] = _lookup(expanding_peak, issue_idx)

    # Relative shape features anchored on causal 24h mean level
    level = out["load_issue_roll24_mean_mw"]
    out["rel_load_at_issue"] = out["load_at_issue_mw"] / level
    out["rel_load_prev_day_same_hour"] = out["load_prev_day_same_hour_mw"] / level
    out["rel_load_lag_48h"] = out["load_lag_48h_mw"] / level
    out["rel_load_prev_week_same_hour"] = out["load_prev_week_same_hour_mw"] / level
    out["rel_load_latest_same_daytype"] = out["load_latest_same_daytype_mw"] / level

    # Also verify prev_day_lag_idx never crosses issue_idx
    assert (prev_day_lag_idx <= issue_idx).all(), "Prev-day same-hour lag crossed issue_ts!"
    assert (hol.index.min() <= issue_idx.max())

    return out
