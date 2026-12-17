"""Automated tests for Phase 09: Final Holdout Evaluation & Explainability."""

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

from src.config import TEST_START, TIMEZONE  # noqa: E402
from src.evaluation.metrics import compute_regression_metrics  # noqa: E402
from src.evaluation.final_evaluation import run_phase09_final_evaluation  # noqa: E402


class TestPhase09FinalEvaluation(unittest.TestCase):
    """Verify final holdout evaluation, horizon/peak coverage, stability, and explainability."""

    def test_final_holdout_evaluation_and_explainability_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            art_dir = tmp_dir / "artifacts"
            # Seed reports folder with CV tables required for generalization comparison
            (art_dir / "reports").mkdir(parents=True, exist_ok=True)
            for fname in ("phase07_before_after_comparison.csv", "phase06_cv_comparison.csv"):
                src = PROJECT_ROOT / "reports" / "experiments" / fname
                (art_dir / "reports" / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

            fig_dir = tmp_dir / "final_figs"
            res = run_phase09_final_evaluation(
                artifacts_dir=art_dir,
                figures_dir=fig_dir,
                n_perm_repeats=2,
                write_outputs=True,
            )

            preds = res["preds_df"]
            obs = res["obs_df"]
            self.assertEqual(len(preds), 8760)
            self.assertEqual(len(obs), 8745)
            self.assertGreaterEqual(preds.index.min(), pd.Timestamp(TEST_START, tz=TIMEZONE))
            self.assertEqual(res["stability_stats"]["n_test_days"], 365)

            # All 24 horizons covered
            self.assertEqual(list(res["horizon_df"]["forecast_horizon_h"]), list(range(1, 25)))
            self.assertEqual(int(res["horizon_df"]["n_hours"].sum()), 8745)

            # Tuned GBR Trial #24 beats strongest statistical baseline clearly
            lb = res["leaderboard_df"]
            self.assertIn("tuned_gbr_trial24", lb.index)
            self.assertIn("seasonal_naive_daytype", lb.index)
            self.assertLess(lb.loc["tuned_gbr_trial24", "MAE (MW)"], lb.loc["seasonal_naive_daytype", "MAE (MW)"])

            # Parity check against independent regression metric calculation
            direct = compute_regression_metrics(obs["actual_mw"], obs["tuned_gbr_trial24"])
            self.assertEqual(lb.loc["tuned_gbr_trial24", "MAE (MW)"], direct["MAE (MW)"])
            self.assertEqual(lb.loc["tuned_gbr_trial24", "WAPE (%)"], direct["WAPE (%)"])

            # Explainability integrity: 63 features, 6 groups, Spearman stability valid [-1, 1]
            self.assertEqual(len(res["perm_periods_df"]), 63)
            self.assertEqual(int(res["group_perm_df"]["n_features"].sum()), 63)
            self.assertFalse(res["summary_payload"]["explainability"]["shap_compatible_in_env"])
            for rho in res["rank_corrs"].values():
                self.assertGreaterEqual(rho, -1.0)
                self.assertLessEqual(rho, 1.0)

            # Outputs written cleanly
            self.assertTrue((art_dir / "processed" / "phase09_final_test_predictions_2025.parquet").exists())
            summary = json.loads((art_dir / "reports" / "phase09_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["selected_model"], "tuned_gbr_trial24")
            self.assertEqual(len(res["figure_paths"]), 5)
            for fp in res["figure_paths"].values():
                self.assertTrue(Path(fp).exists(), f"Missing PNG {fp}")


if __name__ == "__main__":
    unittest.main()
