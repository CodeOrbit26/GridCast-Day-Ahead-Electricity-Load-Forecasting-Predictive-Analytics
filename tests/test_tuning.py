"""Automated tests for Phase 07: Hyperparameter Optimization on DayAheadExpandingCV."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR  # noqa: E402
from src.models.tuning import run_phase07_hpo  # noqa: E402


class TestPhase07HyperparameterOptimization(unittest.TestCase):
    """Verify HPO reproducibility, zero-2025 leakage, sorting, and best model export."""

    def test_hpo_is_reproducible_untouched_holdout_and_saves_best_model(self) -> None:
        eng_path = PROCESSED_DATA_DIR / "engineered_features.parquet"
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1 = run_phase07_hpo(
                engineered_path=eng_path,
                artifacts_dir=Path(tmp1) / "art",
                figures_dir=Path(tmp1) / "fig",
                n_iter_hgbr=2,
                n_iter_gbr=0,
                write_outputs=True,
                verbose=False,
            )
            r2 = run_phase07_hpo(
                engineered_path=eng_path,
                artifacts_dir=Path(tmp2) / "art",
                figures_dir=Path(tmp2) / "fig",
                n_iter_hgbr=2,
                n_iter_gbr=0,
                write_outputs=False,
                verbose=False,
            )

            self.assertTrue(r1["summary_payload"]["holdout_2025_untouched"])
            self.assertEqual(r1["summary_payload"]["total_configs_evaluated"], 4)  # 1+2 HGBR + 1 GBR untuned
            self.assertTrue(r1["trials_df"]["MAE (MW)"].is_monotonic_increasing)

            # Reproducibility
            pd.testing.assert_frame_equal(
                r1["trials_df"].drop(columns=["cv_total_fit_seconds", "cv_mean_fold_fit_seconds"]),
                r2["trials_df"].drop(columns=["cv_total_fit_seconds", "cv_mean_fold_fit_seconds"]),
            )

            # Best model artifact loads and matches train_pool_range end 2024
            bundle = joblib.load(r1["output_paths"]["best_tuned_model_joblib"])
            self.assertEqual(bundle["config"]["train_pool_range"][1], "2024-12-31T23:00:00+05:30")
            eng = pd.read_parquet(eng_path)
            X_sample = eng.loc[eng["split"] == "train", bundle["feature_cols"]].iloc[:24]
            preds = bundle["estimator"].predict(X_sample)
            self.assertEqual(len(preds), 24)
            self.assertTrue(np.isfinite(preds).all())

            for path in {**r1["output_paths"], **r1["figure_paths"]}.values():
                self.assertTrue(Path(path).exists(), f"Missing Phase 07 output {path}")


if __name__ == "__main__":
    unittest.main()
