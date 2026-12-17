"""Automated tests for Phase 01: Data Ingestion, Validation, and Causal Cleaning."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DEMAND_PATH, TIMEZONE  # noqa: E402
from src.data.ingestion import compute_file_sha256, load_raw_demand  # noqa: E402
from src.data.validation import (  # noqa: E402
    apply_causal_cleaning,
    build_duplicate_report,
    build_timestamp_continuity_report,
    check_dst_anomalies,
    check_physical_plausibility,
    detect_extreme_outliers,
    run_phase01_pipeline,
)


class TestPhase01RealDatasetPipeline(unittest.TestCase):
    """Integration checks on the repository regional_demand_hourly.csv dataset."""

    def test_end_to_end_pipeline_preserves_raw_and_passes_checks(self) -> None:
        sha_before = compute_file_sha256(RAW_DEMAND_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_phase01_pipeline(
                raw_path=RAW_DEMAND_PATH,
                artifacts_dir=Path(tmpdir),
                write_outputs=True,
            )
            sha_after = compute_file_sha256(RAW_DEMAND_PATH)
            self.assertEqual(sha_before, sha_after)

            clean_df = res["clean_df"]
            self.assertEqual(len(clean_df), 26304)
            self.assertEqual(str(clean_df.index.tz), TIMEZONE)
            self.assertTrue(clean_df.index.is_monotonic_increasing)
            self.assertEqual(pd.infer_freq(clean_df.index), "h")

            # Missingness and causal preservation
            self.assertEqual(int(clean_df["demand_mw"].isna().sum()), 0)
            self.assertEqual(int(clean_df["demand_mw_raw"].isna().sum()), 52)
            self.assertEqual(int(clean_df["is_demand_imputed"].sum()), 52)
            unmodified = ~clean_df["is_demand_imputed"]
            np.testing.assert_array_equal(
                clean_df.loc[unmodified, "demand_mw"].to_numpy(),
                clean_df.loc[unmodified, "demand_mw_raw"].to_numpy(),
            )

            # Quality reports
            q = res["data_quality_report"]
            self.assertEqual(q["overall_status"], "PASS")
            self.assertTrue(q["raw_file_preserved"])
            self.assertEqual(q["after_cleaning"]["records_deleted"], 0)
            self.assertFalse(res["dst_report"]["dst_anomalies_detected"])
            self.assertEqual(res["continuity_report"]["missing_hourly_intervals_count"], 0)
            self.assertEqual(res["duplicate_report"]["duplicate_timestamp_excess_count"], 0)
            self.assertGreater(res["outlier_summary"]["iqr_flagged_count"], 0)
            self.assertEqual(res["outlier_summary"]["records_deleted"], 0)

            # Check exported files exist
            for out_path in res["output_paths"].values():
                self.assertTrue(Path(out_path).exists())


class TestPhase01ValidationEdgeCases(unittest.TestCase):
    """Unit tests covering failure detection, sorting, outliers, and causal imputation."""

    @staticmethod
    def _make_sample_csv(df: pd.DataFrame, directory: Path) -> Path:
        csv_path = directory / "sample_demand.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    def test_unsorted_timestamps_are_sorted_chronologically(self) -> None:
        ts = pd.date_range("2024-01-01 00:00", periods=48, freq="h")
        df = pd.DataFrame(
            {
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "demand_mw": np.linspace(300.0, 450.0, 48),
                "temperature_c": np.full(48, 20.0),
                "humidity_pct": np.full(48, 55, dtype=int),
                "is_holiday": np.zeros(48, dtype=int),
            }
        ).iloc[::-1]

        with tempfile.TemporaryDirectory() as tmpdir:
            p = self._make_sample_csv(df, Path(tmpdir))
            loaded, meta = load_raw_demand(path=p)
            self.assertFalse(meta["was_already_sorted"])
            self.assertTrue(loaded.index.is_monotonic_increasing)
            self.assertEqual(len(loaded), 48)

    def test_missing_column_and_bad_timestamp_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_col_path = Path(tmpdir) / "missing_col.csv"
            pd.DataFrame({"timestamp": ["2024-01-01 00:00:00"], "demand_mw": [300.0]}).to_csv(
                bad_col_path, index=False
            )
            with self.assertRaises(ValueError):
                load_raw_demand(path=bad_col_path)

            bad_ts_path = Path(tmpdir) / "bad_ts.csv"
            pd.DataFrame(
                {
                    "timestamp": ["not-a-timestamp"],
                    "demand_mw": [300.0],
                    "temperature_c": [20.0],
                    "humidity_pct": [50],
                    "is_holiday": [0],
                }
            ).to_csv(bad_ts_path, index=False)
            with self.assertRaises(ValueError):
                load_raw_demand(path=bad_ts_path)

    def test_duplicate_timestamp_conflict_raises(self) -> None:
        idx = pd.DatetimeIndex(
            ["2024-01-01 00:00:00", "2024-01-01 00:00:00", "2024-01-01 01:00:00"],
            tz=TIMEZONE,
            name="timestamp",
        )
        df = pd.DataFrame(
            {
                "demand_mw": [300.0, 315.0, 295.0],
                "temperature_c": [15.0, 15.0, 14.5],
                "humidity_pct": [60, 60, 62],
                "is_holiday": [0, 0, 0],
            },
            index=idx,
        )
        dup_rep = build_duplicate_report(df, {"exact_duplicate_rows_in_raw": 0})
        self.assertEqual(dup_rep["status"], "FAIL")
        self.assertEqual(len(dup_rep["conflicting_duplicate_timestamps"]), 1)

        df_flagged, _, _ = detect_extreme_outliers(df)
        with self.assertRaises(ValueError):
            apply_causal_cleaning(df_flagged)

    def test_missing_hourly_interval_detected(self) -> None:
        idx = pd.date_range("2024-02-01 00:00", periods=10, freq="h", tz=TIMEZONE)
        idx = idx.delete([4, 5])  # drop 04:00 and 05:00
        df = pd.DataFrame(
            {
                "demand_mw": [350.0] * len(idx),
                "temperature_c": [22.0] * len(idx),
                "humidity_pct": [50] * len(idx),
                "is_holiday": [0] * len(idx),
            },
            index=idx,
        )
        cont = build_timestamp_continuity_report(df)
        self.assertEqual(cont["status"], "FAIL")
        self.assertEqual(cont["missing_hourly_intervals_count"], 2)
        self.assertEqual(len(cont["missing_intervals"]), 1)

    def test_physical_plausibility_catches_negative_demand_and_bad_weather(self) -> None:
        idx = pd.date_range("2024-03-01 00:00", periods=4, freq="h", tz=TIMEZONE)
        df = pd.DataFrame(
            {
                "demand_mw": [300.0, -5.0, 320.0, 330.0],
                "temperature_c": [25.0, 25.0, 80.0, 25.0],
                "humidity_pct": [50, 50, 50, 120],
                "is_holiday": [0, 0, 0, 2],
            },
            index=idx,
        )
        rep = check_physical_plausibility(df)
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["negative_or_zero_demand_count"], 1)
        self.assertEqual(rep["implausible_temperature_count"], 1)
        self.assertEqual(rep["implausible_humidity_count"], 1)
        self.assertEqual(rep["invalid_holiday_flag_count"], 1)

    def test_dst_check_passes_on_asia_kolkata(self) -> None:
        idx = pd.date_range("2024-01-01 00:00", "2024-12-31 23:00", freq="h", tz=TIMEZONE)
        dst_rep = check_dst_anomalies(idx, timezone=TIMEZONE)
        self.assertEqual(dst_rep["status"], "PASS")
        self.assertEqual(dst_rep["observed_utc_offsets"], ["+0530"])
        self.assertEqual(dst_rep["offset_transition_count"], 0)
        self.assertEqual(dst_rep["calendar_days_checked"], 366)

    def test_causal_imputation_has_zero_future_leakage(self) -> None:
        idx = pd.date_range("2024-04-01 00:00", periods=72, freq="h", tz=TIMEZONE)
        demand = 350.0 + 40.0 * np.sin(2 * np.pi * idx.hour.to_numpy() / 24.0)
        df_a = pd.DataFrame(
            {
                "demand_mw": demand.copy(),
                "temperature_c": np.full(72, 28.0),
                "humidity_pct": np.full(72, 45, dtype=int),
                "is_holiday": np.zeros(72, dtype=int),
            },
            index=idx,
        )
        # Missing block spanning midnight between day 2 and day 3 (hours 46..50)
        df_a.iloc[46:50, df_a.columns.get_loc("demand_mw")] = np.nan

        df_b = df_a.copy()
        # Perturb all values strictly after the missing block
        df_b.iloc[50:, df_b.columns.get_loc("demand_mw")] += 500.0

        fa, _, _ = detect_extreme_outliers(df_a)
        fb, _, _ = detect_extreme_outliers(df_b)
        ca, _ = apply_causal_cleaning(fa)
        cb, _ = apply_causal_cleaning(fb)

        np.testing.assert_array_equal(
            ca["demand_mw"].iloc[46:50].to_numpy(),
            cb["demand_mw"].iloc[46:50].to_numpy(),
        )


if __name__ == "__main__":
    unittest.main()
