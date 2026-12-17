"""Chronological splitting and day-ahead forecast-origin iteration utilities."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

from src.config import DEFAULT_ISSUE_HOUR, TEST_START, TIMEZONE, TRAIN_END

DEFAULT_CV_PERIODS_2024: tuple[tuple[str, str, str], ...] = (
    ("Fold 1: Jan-Feb 2024 (Winter)", "2024-01-01", "2024-02-29"),
    ("Fold 2: Mar-Apr 2024 (Spring/Summer)", "2024-03-01", "2024-04-30"),
    ("Fold 3: May-Jun 2024 (Heat/Pre-Monsoon)", "2024-05-01", "2024-06-30"),
    ("Fold 4: Jul-Aug 2024 (Core Monsoon)", "2024-07-01", "2024-08-31"),
    ("Fold 5: Sep-Oct 2024 (Post-Monsoon)", "2024-09-01", "2024-10-31"),
    ("Fold 6: Nov-Dec 2024 (Winter Peak)", "2024-11-01", "2024-12-31"),
)


@dataclass(frozen=True)
class FoldSpec:
    """Explicit temporal audit metadata for one expanding-window CV fold."""

    fold_id: int
    period_label: str
    issue_hour: int
    forecast_horizon_hours: int
    train_start: str
    train_end: str
    first_issue_ts: str
    last_issue_ts: str
    val_start: str
    val_end: str
    gap_hours: int
    n_train_rows: int
    n_train_observed: int
    n_val_rows: int
    n_val_observed: int
    n_val_days: int
    min_history_days: int


def _to_tz_timestamp(value: str | pd.Timestamp, timezone: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(timezone)
    return ts.tz_convert(timezone)


def get_chronological_splits(
    df: pd.DataFrame,
    train_end: str | pd.Timestamp = TRAIN_END,
    test_start: str | pd.Timestamp = TEST_START,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-series data chronologically without shuffling or overlap."""
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("Input DataFrame must use a timezone-aware DatetimeIndex.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Input DataFrame must be chronologically sorted before splitting.")

    tz_name = str(df.index.tz)
    tr_end = _to_tz_timestamp(train_end, tz_name)
    te_start = _to_tz_timestamp(test_start, tz_name)
    if tr_end >= te_start:
        raise ValueError(f"train_end ({tr_end}) must strictly precede test_start ({te_start}).")

    train_df = df.loc[:tr_end].copy()
    test_df = df.loc[te_start:].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Chronological split produced an empty train or test partition.")
    assert train_df.index.max() < test_df.index.min()
    return train_df, test_df


def iter_day_ahead_origins(
    df: pd.DataFrame,
    start_ts: str | pd.Timestamp = TEST_START,
    end_ts: str | pd.Timestamp | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
) -> Iterator[tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame, pd.DatetimeIndex]]:
    """Yield chronological day-ahead origins with strictly truncated history.

    For each calendar day D in [start_ts, end_ts], computes:
        issue_ts = (D - 1 day) at ``issue_hour``:00 local time
        history_df = df.loc[:issue_ts]  (strictly excludes day D and post-cutoff D-1)
        target_index = 24 hourly timestamps (00:00..23:00) of calendar day D.
    """
    if not (0 <= issue_hour <= 23):
        raise ValueError(f"issue_hour must be in [0, 23], got {issue_hour}.")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("Input DataFrame must use a timezone-aware DatetimeIndex.")

    tz_name = str(df.index.tz) if df.index.tz is not None else TIMEZONE
    start = _to_tz_timestamp(start_ts, tz_name).normalize()
    end = (
        df.index.max().normalize()
        if end_ts is None
        else _to_tz_timestamp(end_ts, tz_name).normalize()
    )

    days = pd.date_range(start, end, freq="D", tz=tz_name)
    for target_day in days:
        issue_ts = (target_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
        target_index = pd.date_range(
            target_day, target_day + pd.Timedelta(hours=23), freq="h", tz=tz_name
        )
        history_df = df.loc[:issue_ts]
        if history_df.empty:
            raise ValueError(
                f"No historical data available prior to issue time {issue_ts.isoformat()}."
            )
        assert history_df.index.max() <= issue_ts
        assert issue_ts < target_index[0]
        yield target_day, issue_ts, history_df, target_index


class DayAheadExpandingCV(BaseCrossValidator):
    """Calendar-day-aligned, issue-time-aware expanding-window CV splitter.

    Unlike standard ``sklearn.model_selection.TimeSeriesSplit``, this splitter:
    1. Aligns every validation fold strictly to complete calendar days (00:00..23:00),
       preserving the 24-hour day-ahead forecast horizon without mid-day splits.
    2. Enforces a strict forecast issue-time cutoff on training rows: for validation
       beginning on day D_start, training ends at or before
       ``first_issue_ts = (D_start - 1 day) + issue_hour:00``.
    3. Ensures every validation fold has sufficient prior history for lag features.
    """

    def __init__(
        self,
        validation_periods: Sequence[tuple[str, str, str]] = DEFAULT_CV_PERIODS_2024,
        issue_hour: int = DEFAULT_ISSUE_HOUR,
        min_train_days: int = 180,
    ) -> None:
        if not validation_periods:
            raise ValueError("validation_periods cannot be empty.")
        if not (0 <= issue_hour <= 23):
            raise ValueError(f"issue_hour must be in [0, 23], got {issue_hour}.")
        self.validation_periods = tuple(validation_periods)
        self.issue_hour = int(issue_hour)
        self.min_train_days = int(min_train_days)

    def get_n_splits(
        self, X: pd.DataFrame | None = None, y: object = None, groups: object = None
    ) -> int:
        return len(self.validation_periods)

    def _validate_index(self, X: pd.DataFrame) -> pd.DatetimeIndex:
        if not hasattr(X, "index") or not isinstance(X.index, pd.DatetimeIndex):
            raise ValueError("DayAheadExpandingCV requires a DataFrame with a DatetimeIndex.")
        if X.index.tz is None:
            raise ValueError("DatetimeIndex must be timezone-aware.")
        if not X.index.is_monotonic_increasing:
            raise ValueError("DatetimeIndex must be sorted chronologically.")
        return X.index

    def _compute_fold_bounds(
        self, idx: pd.DatetimeIndex, val_start_str: str, val_end_str: str
    ) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        tz_name = str(idx.tz)
        val_start_ts = _to_tz_timestamp(val_start_str, tz_name).normalize()
        val_end_ts = _to_tz_timestamp(val_end_str, tz_name).normalize() + pd.Timedelta(hours=23)
        first_issue_ts = (val_start_ts - pd.Timedelta(days=1)) + pd.Timedelta(hours=self.issue_hour)
        last_issue_ts = (val_end_ts.normalize() - pd.Timedelta(days=1)) + pd.Timedelta(
            hours=self.issue_hour
        )
        return first_issue_ts, last_issue_ts, val_start_ts, val_end_ts

    def split(
        self, X: pd.DataFrame, y: object = None, groups: object = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        idx = self._validate_index(X)
        prev_val_end: pd.Timestamp | None = None

        for fold_id, (_, start_str, end_str) in enumerate(self.validation_periods, start=1):
            first_issue_ts, _, val_start_ts, val_end_ts = self._compute_fold_bounds(
                idx, start_str, end_str
            )
            if prev_val_end is not None and val_start_ts <= prev_val_end:
                raise ValueError(
                    f"Overlapping validation fold {fold_id}: {val_start_ts} <= {prev_val_end}."
                )
            prev_val_end = val_end_ts

            train_mask = idx <= first_issue_ts
            val_mask = (idx >= val_start_ts) & (idx <= val_end_ts)

            train_pos = np.flatnonzero(train_mask)
            val_pos = np.flatnonzero(val_mask)

            if len(train_pos) == 0 or len(val_pos) == 0:
                raise ValueError(f"Empty train or validation partition in fold {fold_id}.")
            if len(val_pos) % 24 != 0:
                raise ValueError(
                    f"Fold {fold_id} validation length ({len(val_pos)}) is not a multiple of 24h."
                )

            train_days = (idx[train_pos[-1]] - idx[train_pos[0]]).days + 1
            if train_days < self.min_train_days:
                raise ValueError(
                    f"Fold {fold_id} has {train_days} training days < required {self.min_train_days}."
                )

            assert idx[train_pos[-1]] <= first_issue_ts < idx[val_pos[0]]
            assert np.intersect1d(train_pos, val_pos).size == 0
            yield train_pos, val_pos

    def describe_folds(self, df: pd.DataFrame) -> list[FoldSpec]:
        """Return detailed temporal metadata for every fold."""
        idx = self._validate_index(df)
        obs_col = df["is_observed"].to_numpy(dtype=bool) if "is_observed" in df.columns else np.ones(len(df), dtype=bool)
        specs: list[FoldSpec] = []

        for fold_id, ((label, start_str, end_str), (tr_pos, va_pos)) in enumerate(
            zip(self.validation_periods, self.split(df)), start=1
        ):
            first_issue_ts, last_issue_ts, _, _ = self._compute_fold_bounds(
                idx, start_str, end_str
            )
            tr_start = idx[tr_pos[0]]
            tr_end = idx[tr_pos[-1]]
            va_start = idx[va_pos[0]]
            va_end = idx[va_pos[-1]]
            gap_h = int((va_start - tr_end).total_seconds() // 3600) - 1

            specs.append(
                FoldSpec(
                    fold_id=fold_id,
                    period_label=label,
                    issue_hour=self.issue_hour,
                    forecast_horizon_hours=24,
                    train_start=tr_start.isoformat(),
                    train_end=tr_end.isoformat(),
                    first_issue_ts=first_issue_ts.isoformat(),
                    last_issue_ts=last_issue_ts.isoformat(),
                    val_start=va_start.isoformat(),
                    val_end=va_end.isoformat(),
                    gap_hours=gap_h,
                    n_train_rows=int(len(tr_pos)),
                    n_train_observed=int(obs_col[tr_pos].sum()),
                    n_val_rows=int(len(va_pos)),
                    n_val_observed=int(obs_col[va_pos].sum()),
                    n_val_days=int(len(va_pos) // 24),
                    min_history_days=int((tr_end - tr_start).days + 1),
                )
            )
        return specs

    def folds_to_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return fold metadata as a clean pandas DataFrame."""
        return pd.DataFrame([asdict(s) for s in self.describe_folds(df)])
