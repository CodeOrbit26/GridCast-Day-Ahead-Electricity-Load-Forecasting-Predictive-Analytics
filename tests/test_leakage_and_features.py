"""Automated leakage validation and feature engineering tests (Phase 04)."""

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

from src.features.pipeline import (  # noqa: E402
    TrainOnlyFeatureScaler,
    build_day_ahead_features,
    build_engineered_dataset,
    extract_holiday_dates,
    run_phase04_feature_engineering,
)
from src.features.registry import BLOCKED_FEATURE_NAMES, MODEL_FEATURE_NAMES  # noqa: E402
from src.config import CLEAN_DEMAND_PARQUET_PATH  # noqa: E402
from src.data.eda import load_validated_demand  # noqa: E402


class TestPhase04LeakageAndFeatures(unittest.TestCase):
    """Strict leakage, causality, scaler, and equivalence verification for Phase 04."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_validated_demand(CLEAN_DEMAND_PARQUET_PATH)
        cls.holiday_dates = extract_holiday_dates(cls.df)

    def test_blocked_future_columns_are_never_in_feature_matrix(self) -> None:
        forbidden = set(BLOCKED_FEATURE_NAMES) | {
            "demand_mw",
            "demand_mw_raw",
            "temperature_c",
            "humidity_pct",
            "lag_1",
        }
        overlap = forbidden.intersection(MODEL_FEATURE_NAMES)
        self.assertEqual(overlap, set())

    def test_perturbation_of_future_demand_and_weather_causes_zero_feature_change(self) -> None:
        target_day = pd.Timestamp("2025-05-15", tz=self.df.index.tz)
        for issue_hour in (23, 12):
            issue_ts = (target_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
            df_pert = self.df.copy()
            # Mutate ALL future demand, temperature, and humidity strictly after issue_ts
            after_mask = df_pert.index > issue_ts
            df_pert.loc[after_mask, "demand_mw"] += 750.0
            df_pert.loc[after_mask, "temperature_c"] += 30.0
            df_pert.loc[after_mask, "humidity_pct"] = 99

            eng_orig = build_engineered_dataset(self.df, issue_hour=issue_hour, drop_warmup=True)
            eng_pert = build_engineered_dataset(df_pert, issue_hour=issue_hour, drop_warmup=True)

            day_slice = slice("2025-05-15 00:00:00", "2025-05-15 23:00:00")
            X_orig = eng_orig.loc[day_slice, list(MODEL_FEATURE_NAMES)]
            X_pert = eng_pert.loc[day_slice, list(MODEL_FEATURE_NAMES)]
            self.assertEqual(len(X_orig), 24)
            pd.testing.assert_frame_equal(X_orig, X_pert, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_batch_features_match_strictly_truncated_single_origin_calls(self) -> None:
        eng_batch = build_engineered_dataset(self.df, issue_hour=23, drop_warmup=True)
        test_days = ["2025-01-01", "2025-08-15", "2025-08-16", "2025-12-29"]

        for day_str in test_days:
            day_ts = pd.Timestamp(day_str, tz=self.df.index.tz)
            issue_ts = (day_ts - pd.Timedelta(days=1)) + pd.Timedelta(hours=23)
            target_idx = pd.date_range(day_ts, day_ts + pd.Timedelta(hours=23), freq="h", tz=self.df.index.tz)
            if hasattr(self.df.index, "unit") and hasattr(target_idx, "as_unit"):
                target_idx = target_idx.as_unit(self.df.index.unit)
            truncated_hist = self.df.loc[:issue_ts]

            X_single = build_day_ahead_features(
                history_df=truncated_hist,
                target_index=target_idx,
                holiday_dates=self.holiday_dates,
                issue_hour=23,
                enforce_single_origin_cutoff=True,
            )
            X_batch_day = eng_batch.loc[target_idx, list(MODEL_FEATURE_NAMES)]
            pd.testing.assert_frame_equal(
                X_single, X_batch_day, check_exact=False, check_freq=False, rtol=1e-12, atol=1e-12
            )

    def test_enforce_single_origin_cutoff_rejects_future_rows(self) -> None:
        day_ts = pd.Timestamp("2025-05-15", tz=self.df.index.tz)
        target_idx = pd.date_range(day_ts, day_ts + pd.Timedelta(hours=23), freq="h", tz=self.df.index.tz)
        with self.assertRaises(ValueError):
            build_day_ahead_features(
                history_df=self.df,
                target_index=target_idx,
                holiday_dates=self.holiday_dates,
                issue_hour=23,
                enforce_single_origin_cutoff=True,
            )

    def test_scaler_fits_exclusively_on_training_split(self) -> None:
        eng = build_engineered_dataset(self.df, issue_hour=23, drop_warmup=True)
        tr = eng.loc[eng["split"] == "train", list(MODEL_FEATURE_NAMES)]
        te = eng.loc[eng["split"] == "test", list(MODEL_FEATURE_NAMES)].copy()
        te_mutated = te * 100.0 + 5000.0

        scaler_a = TrainOnlyFeatureScaler(MODEL_FEATURE_NAMES).fit(tr)
        scaler_b = TrainOnlyFeatureScaler(MODEL_FEATURE_NAMES).fit(tr)
        np.testing.assert_array_equal(scaler_a.scaler.mean_, scaler_b.scaler.mean_)
        np.testing.assert_array_equal(scaler_a.scaler.scale_, scaler_b.scaler.scale_)

        # Ensure transforming mutated test data never alters fitted parameters
        _ = scaler_a.transform(te_mutated)
        np.testing.assert_array_equal(scaler_a.scaler.mean_, scaler_b.scaler.mean_)

    def test_end_to_end_phase04_pipeline_exports_clean_engineered_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res = run_phase04_feature_engineering(
                clean_path=CLEAN_DEMAND_PARQUET_PATH,
                artifacts_dir=tmp / "artifacts",
                reports_md_dir=tmp / "reports",
                figures_dir=tmp / "figures",
                write_outputs=True,
            )
            summary = res["summary_payload"]
            self.assertEqual(summary["nan_count_in_features"], 0)
            self.assertEqual(summary["warmup_rows_dropped"], 720)
            self.assertEqual(summary["test_rows"], 8760)
            self.assertEqual(summary["test_observed_rows"], 8745)
            self.assertEqual(summary["train_rows"], 16824)
            self.assertEqual(res["correlation_summary"]["train_observed_rows"], summary["train_observed_rows"])
            for path in res["output_paths"].values():
                self.assertTrue(Path(path).exists(), f"Missing output {path}")


if __name__ == "__main__":
    unittest.main()
