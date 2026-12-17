"""Automated tests for Phase 08: Comprehensive Error Analysis (2024 CV Only)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, TEST_START, TIMEZONE  # noqa: E402
from src.evaluation.error_analysis import run_phase08_error_analysis  # noqa: E402


class TestPhase08ErrorAnalysis(unittest.TestCase):
    """Verify Phase 08 metrics, holdout isolation, attribution completeness, and chart exports."""

    def test_error_analysis_integrity_bounds_and_visual_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            art_dir = tmp_dir / "artifacts"
            fig_dir = tmp_dir / "figures_err"

            res = run_phase08_error_analysis(
                artifacts_dir=art_dir,
                figures_dir=fig_dir,
                write_outputs=True,
            )

            self.assertTrue(res["holdout_2025_untouched"])
            test_ts = pd.Timestamp(TEST_START, tz=TIMEZONE)
            self.assertLess(res["full_24_df"].index.max(), test_ts)
            self.assertEqual(len(res["full_24_df"]), 8784)  # Leap year 2024
            self.assertEqual(res["residual_stats"]["n_observed_hours"], 8774)

            # Horizon coverage & MAE parity check
            horizon_df = res["horizon_df"]
            self.assertEqual(list(horizon_df["forecast_horizon_h"]), list(range(1, 25)))
            self.assertEqual(int(horizon_df["n_hours"].sum()), 8774)
            weighted_mae = float(
                np.average(horizon_df["MAE (MW)"], weights=horizon_df["n_hours"])
            )
            self.assertAlmostEqual(weighted_mae, res["overall_metrics"]["MAE (MW)"], places=2)

            # Disjoint/exhaustive extreme error attribution sums
            attr = res["attribution_df"]
            for thresh in (30, 40):
                sub = attr.loc[attr["threshold_mw"] == thresh]
                self.assertFalse(sub.empty)
                self.assertEqual(int(sub["count_hours"].sum()), int(sub["total_severe_hours"].iloc[0]))
                self.assertAlmostEqual(float(sub["share_pct"].sum()), 100.0, delta=0.15)

            # Worst-days table distinguishes proven evidence from hypotheses
            worst = res["worst_days_df"]
            self.assertEqual(len(worst), 12)
            self.assertTrue(worst["MAE (MW)"].is_monotonic_decreasing)
            self.assertTrue((worst["proven_evidence"].str.len() > 20).all())
            self.assertTrue((worst["hypothesis"].str.len() > 20).all())

            # Sign convention: MBE = mean(pred - actual)
            obs = res["obs_df"]
            expected_mbe = float((obs["tuned_best_mw"] - obs["actual_mw"]).mean())
            self.assertAlmostEqual(res["overall_metrics"]["MBE (MW)"], round(expected_mbe, 3), places=3)

            # Check files and 7 visualization PNGs exist
            summary_json = art_dir / "reports" / "phase08_error_summary.json"
            self.assertTrue(summary_json.exists())
            payload = json.loads(summary_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["holdout_2025_untouched"])
            self.assertEqual(len(res["figure_paths"]), 7)
            for p in res["figure_paths"].values():
                self.assertTrue(Path(p).exists(), f"Missing PNG: {p}")

    def test_rejects_predictions_touching_2025_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_p7 = Path(tmp) / "bad_p7.parquet"
            p7 = pd.read_parquet(PROCESSED_DATA_DIR / "phase07_tuned_cv_predictions_2024.parquet")
            # Shift index by +366 days so it enters 2025
            bad = p7.copy()
            bad.index = bad.index + pd.Timedelta(days=366)
            bad.to_parquet(bad_p7)

            with self.assertRaisesRegex(ValueError, "Holdout leakage violation"):
                run_phase08_error_analysis(phase07_oof_path=bad_p7, write_outputs=False)


if __name__ == "__main__":
    unittest.main()
