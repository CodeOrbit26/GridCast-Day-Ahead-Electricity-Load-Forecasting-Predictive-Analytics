"""Automated tests for Phase 03: Chronological Splitting, Metrics, Leakage, and Baselines."""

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

from src.models.baselines import (  # noqa: E402
    BASELINE_MODEL_COLS,
    generate_day_ahead_baseline_forecasts,
    predict_seasonal_naive_daytype,
    run_phase03_baselines,
)
from src.config import CLEAN_DEMAND_PARQUET_PATH, TIMEZONE  # noqa: E402
from src.data.eda import load_validated_demand  # noqa: E402
from src.evaluation.metrics import compute_regression_metrics  # noqa: E402
from src.utils.splitting import get_chronological_splits, iter_day_ahead_origins  # noqa: E402


class TestPhase03SplittingAndMetrics(unittest.TestCase):
    """Validate chronological splitting and evaluation metric formulas."""

    def test_chronological_split_strictly_ordered_and_rejects_overlap(self) -> None:
        idx = pd.date_range("2024-12-30 00:00", "2025-01-02 23:00", freq="h", tz=TIMEZONE)
        df = pd.DataFrame({"demand_mw": np.linspace(300.0, 400.0, len(idx))}, index=idx)
        tr, te = get_chronological_splits(df, "2024-12-31 23:00:00", "2025-01-01 00:00:00")
        self.assertEqual(len(tr), 48)
        self.assertEqual(len(te), 48)
        self.assertLess(tr.index.max(), te.index.min())

        with self.assertRaises(ValueError):
            get_chronological_splits(df, "2025-01-01 00:00:00", "2025-01-01 00:00:00")

    def test_metrics_exact_values_and_zero_target_guard(self) -> None:
        actual = np.array([100.0, 200.0])
        pred = np.array([110.0, 180.0])
        m = compute_regression_metrics(actual, pred)
        # errors: +10, -20 -> MAE=15, RMSE=sqrt((100+400)/2)=sqrt(250)=15.811, MBE=-5
        # MAPE = (10/100 + 20/200)/2 * 100 = 10.0%
        # WAPE = (10+20)/(100+200) * 100 = 10.0%
        # sMAPE = (2*10/210 + 2*20/380)/2 * 100 = 10.025%
        self.assertAlmostEqual(m["MAE (MW)"], 15.0, places=3)
        self.assertAlmostEqual(m["RMSE (MW)"], np.sqrt(250.0), places=3)
        self.assertAlmostEqual(m["MAPE (%)"], 10.0, places=3)
        self.assertAlmostEqual(m["WAPE (%)"], 10.0, places=3)
        self.assertAlmostEqual(m["MBE (MW)"], -5.0, places=3)

        with self.assertRaises(ValueError):
            compute_regression_metrics(np.array([0.0, 100.0]), np.array([5.0, 100.0]))


class TestPhase03LeakageAndBaselines(unittest.TestCase):
    """Verify strict causality, day-type lookup, and end-to-end baseline execution."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_validated_demand(CLEAN_DEMAND_PARQUET_PATH)

    def test_iter_day_ahead_origins_enforces_issue_cutoff(self) -> None:
        for issue_hour in (12, 23):
            origins = list(
                iter_day_ahead_origins(
                    self.df,
                    start_ts="2025-01-01 00:00:00",
                    end_ts="2025-01-03 23:00:00",
                    issue_hour=issue_hour,
                )
            )
            self.assertEqual(len(origins), 3)
            for _, issue_ts, history_df, target_idx in origins:
                self.assertEqual(len(target_idx), 24)
                self.assertLessEqual(history_df.index.max(), issue_ts)
                self.assertLess(issue_ts, target_idx[0])

    def test_future_perturbation_causes_zero_prediction_change(self) -> None:
        # Case 1: issue_hour = 23 -> forecasting 2025-01-01 cannot see >= 2025-01-01 00:00
        df_pert = self.df.copy()
        df_pert.loc["2025-01-01 00:00:00":, "demand_mw"] += 999.0

        p_orig = generate_day_ahead_baseline_forecasts(
            self.df, start_ts="2025-01-01 00:00:00", end_ts="2025-01-01 23:00:00", issue_hour=23
        )
        p_pert = generate_day_ahead_baseline_forecasts(
            df_pert, start_ts="2025-01-01 00:00:00", end_ts="2025-01-01 23:00:00", issue_hour=23
        )
        for col in BASELINE_MODEL_COLS:
            np.testing.assert_array_equal(p_orig[col].to_numpy(), p_pert[col].to_numpy())

        # Case 2: issue_hour = 12 -> forecasting 2025-05-11 cannot see >= 2025-05-10 13:00
        df_pert2 = self.df.copy()
        df_pert2.loc["2025-05-10 13:00:00":, "demand_mw"] += 500.0
        p2_orig = generate_day_ahead_baseline_forecasts(
            self.df, start_ts="2025-05-11 00:00:00", end_ts="2025-05-11 23:00:00", issue_hour=12
        )
        p2_pert = generate_day_ahead_baseline_forecasts(
            df_pert2, start_ts="2025-05-11 00:00:00", end_ts="2025-05-11 23:00:00", issue_hour=12
        )
        for col in BASELINE_MODEL_COLS:
            np.testing.assert_array_equal(p2_orig[col].to_numpy(), p2_pert[col].to_numpy())

    def test_seasonal_naive_daytype_skips_mismatching_holiday(self) -> None:
        # 2024-01-01 Mon (Weekday=300), 2024-01-02 Tue (Holiday=200), predict 2024-01-03 Wed (Weekday)
        idx = pd.date_range("2024-01-01 00:00", "2024-01-02 23:00", freq="h", tz=TIMEZONE)
        hol = np.concatenate([np.zeros(24, dtype=int), np.ones(24, dtype=int)])
        dem = np.concatenate([np.full(24, 300.0), np.full(24, 200.0)])
        hist = pd.DataFrame({"demand_mw": dem, "is_holiday": hol}, index=idx)
        target_idx = pd.date_range("2024-01-03 00:00", "2024-01-03 23:00", freq="h", tz=TIMEZONE)

        pred = predict_seasonal_naive_daytype(hist, target_idx, target_is_holiday=0)
        np.testing.assert_array_equal(pred, np.full(24, 300.0))

    def test_end_to_end_phase03_baselines_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res = run_phase03_baselines(
                clean_path=CLEAN_DEMAND_PARQUET_PATH,
                artifacts_dir=tmp / "artifacts",
                figures_dir=tmp / "figures",
                write_outputs=True,
            )
            payload = res["report_payload"]
            self.assertEqual(payload["issued_forecast_hours"], 8760)
            self.assertEqual(payload["evaluated_observed_hours"], 8745)
            self.assertEqual(payload["excluded_imputed_hours"], 15)
            self.assertEqual(len(res["leaderboard_primary"]), len(BASELINE_MODEL_COLS))
            self.assertEqual(len(res["figure_paths"]), 4)
            for p in {**res["output_paths"], **res["figure_paths"]}.values():
                self.assertTrue(Path(p).exists(), f"Missing output {p}")


if __name__ == "__main__":
    unittest.main()
