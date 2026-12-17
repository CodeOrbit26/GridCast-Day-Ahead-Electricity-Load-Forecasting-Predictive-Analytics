"""Deterministic calendar and cyclical feature builders (Future-Known at forecast issue time)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_ISSUE_HOUR, SEASON_MAP

SEASON_TO_CODE: dict[str, int] = {
    "Winter": 0,
    "Summer": 1,
    "Monsoon": 2,
    "Post-monsoon": 3,
}


def classify_day_type(ts: pd.Timestamp, is_holiday: int) -> str:
    """Classify a timestamp into Weekday, Saturday, Sunday, or Holiday."""
    if int(is_holiday) == 1:
        return "Holiday"
    dow = int(ts.day_of_week)
    if dow == 5:
        return "Saturday"
    if dow == 6:
        return "Sunday"
    return "Weekday"


def build_calendar_and_cyclical_features(
    target_index: pd.DatetimeIndex,
    is_holiday: pd.Series | np.ndarray | None = None,
    prev_day_is_holiday: pd.Series | np.ndarray | None = None,
    next_day_is_holiday: pd.Series | np.ndarray | None = None,
    holiday_dates: set[object] | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
) -> pd.DataFrame:
    """Build deterministic calendar and cyclical encodings for target timestamps.

    All features returned here depend strictly on the target calendar timestamp,
    the deterministic public holiday calendar, and the forecast issue hour on D-1.
    """
    if not isinstance(target_index, pd.DatetimeIndex):
        raise ValueError("target_index must be a pandas DatetimeIndex.")
    if not (0 <= issue_hour <= 23):
        raise ValueError(f"issue_hour must be in [0, 23], got {issue_hour}.")

    if holiday_dates is not None:
        hol = np.asarray([1 if ts.date() in holiday_dates else 0 for ts in target_index], dtype="int64")
        prev_hol = np.asarray(
            [1 if (ts - pd.Timedelta(days=1)).date() in holiday_dates else 0 for ts in target_index],
            dtype="int64",
        )
        next_hol = np.asarray(
            [1 if (ts + pd.Timedelta(days=1)).date() in holiday_dates else 0 for ts in target_index],
            dtype="int64",
        )
    else:
        if is_holiday is None:
            raise ValueError("Either is_holiday or holiday_dates must be provided.")
        hol = np.asarray(is_holiday, dtype="int64")
        if len(hol) != len(target_index):
            raise ValueError("is_holiday length must match target_index length.")
        prev_hol = (
            pd.Series(hol, index=target_index).shift(24).fillna(0).to_numpy(dtype="int64")
            if prev_day_is_holiday is None
            else np.asarray(prev_day_is_holiday, dtype="int64")
        )
        next_hol = (
            pd.Series(hol, index=target_index).shift(-24).fillna(0).to_numpy(dtype="int64")
            if next_day_is_holiday is None
            else np.asarray(next_day_is_holiday, dtype="int64")
        )

    out = pd.DataFrame(index=target_index)
    out.index.name = "timestamp"

    # A. Calendar features
    hour = target_index.hour.to_numpy(dtype="int64")
    dow = target_index.day_of_week.to_numpy(dtype="int64")
    dom = target_index.day.to_numpy(dtype="int64")
    month = target_index.month.to_numpy(dtype="int64")
    doy = target_index.day_of_year.to_numpy(dtype="int64")

    out["hour"] = hour
    out["day_of_week"] = dow
    out["day_of_month"] = dom
    out["month"] = month
    out["day_of_year"] = doy
    out["is_weekend"] = (dow >= 5).astype("int64")
    out["is_holiday"] = hol
    out["prev_day_is_holiday"] = prev_hol
    out["next_day_is_holiday"] = next_hol

    seasons = pd.Series(month).map(SEASON_MAP)
    out["season_code"] = seasons.map(SEASON_TO_CODE).to_numpy(dtype="int64")
    out["is_season_winter"] = (seasons == "Winter").to_numpy(dtype="int64")
    out["is_season_summer"] = (seasons == "Summer").to_numpy(dtype="int64")
    out["is_season_monsoon"] = (seasons == "Monsoon").to_numpy(dtype="int64")
    out["is_season_post_monsoon"] = (seasons == "Post-monsoon").to_numpy(dtype="int64")

    # Lead hours from D-1 issue_hour:00 to target timestamp (D, hour:00)
    out["forecast_horizon_h"] = (24 - issue_hour) + hour

    # C. Cyclical features
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    return out
