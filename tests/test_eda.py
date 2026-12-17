"""Automated tests for Phase 02: Exploratory Data Analysis and Visualizations."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLEAN_DEMAND_PARQUET_PATH  # noqa: E402
from src.data.eda import (  # noqa: E402
    compute_autocorrelation,
    compute_hourly_profile,
    compute_overall_distribution_stats,
    compute_weekly_profile,
    load_validated_demand,
    run_phase02_eda,
)


class TestPhase02EDA(unittest.TestCase):
    """Validate EDA analytical outputs and figure generation on the cleaned dataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_validated_demand(CLEAN_DEMAND_PARQUET_PATH)

    def test_overall_stats_exclude_imputed_hours_and_match_bounds(self) -> None:
        stats = compute_overall_distribution_stats(self.df)
        self.assertEqual(stats["total_grid_hours"], 26304)
        self.assertEqual(stats["observed_hours"], 26252)
        self.assertEqual(stats["imputed_hours"], 52)
        self.assertGreater(stats["max_mw"], stats["q95_mw"])
        self.assertGreater(stats["q95_mw"], stats["median_mw"])
        self.assertGreater(stats["median_mw"], stats["min_mw"])
        self.assertGreater(stats["overall_load_factor"], 0.0)
        self.assertLess(stats["overall_load_factor"], 1.0)

    def test_hourly_and_weekly_profiles_complete(self) -> None:
        hourly = compute_hourly_profile(self.df)
        self.assertEqual(len(hourly), 24)
        self.assertTrue((hourly["p95_mw"] >= hourly["median_mw"]).all())

        weekly, wk_summary = compute_weekly_profile(self.df)
        self.assertEqual(len(weekly), 7)
        self.assertLess(wk_summary["sunday_vs_weekday_pct"], 0.0)

    def test_autocorrelation_lags_present(self) -> None:
        acf_res = compute_autocorrelation(self.df, nlags=168)
        self.assertEqual(len(acf_res["acf"]), 169)
        self.assertGreater(acf_res["acf"][24], 0.5)
        self.assertGreater(acf_res["acf"][168], 0.5)

    def test_run_phase02_eda_writes_figures_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rep_dir = tmp / "reports"
            fig_dir = tmp / "figures"
            res = run_phase02_eda(
                clean_path=CLEAN_DEMAND_PARQUET_PATH,
                reports_dir=rep_dir,
                figures_dir=fig_dir,
                write_outputs=True,
            )
            self.assertTrue((rep_dir / "phase02_eda_summary.json").exists())
            self.assertEqual(len(res["figure_paths"]), 10)
            for path in res["figure_paths"].values():
                p = Path(path)
                self.assertTrue(p.exists(), f"Missing generated figure {p}")
                self.assertGreater(p.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
