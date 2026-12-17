"""Automated tests for Phase 06: Gradient Boosting Models, Multi-Horizon Strategies & Tracking."""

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

from src.config import PROCESSED_DATA_DIR, RANDOM_STATE  # noqa: E402
from src.models.estimators import (  # noqa: E402
    DailyMultiOutputForecaster,
    ModelSpec,
    PerHorizon24Forecaster,
    build_daily_origin_design,
    get_hourly_feature_cols,
)
from src.models.training import run_phase06_gbdt_cv  # noqa: E402
from src.evaluation.validation_cv import load_engineered_dataset  # noqa: E402


class TestPhase06ModelsAndTraining(unittest.TestCase):
    """Validate GBDT strategies, reproducibility, serialization, and untouched 2025 holdout."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.eng_path = PROCESSED_DATA_DIR / "engineered_features.parquet"
        cls.eng_df = load_engineered_dataset(cls.eng_path)
        cls.train_pool = cls.eng_df.loc[cls.eng_df["split"] == "train"].copy()
        cls.fast_specs = (
            ModelSpec(
                model_id="fast_hgbr_ratio",
                display_name="Fast HistGBR Ratio",
                algorithm_family="HistGradientBoostingRegressor",
                strategy="global_pooled",
                target_mode="ratio",
                params={"max_iter": 25, "learning_rate": 0.1, "random_state": RANDOM_STATE},
                justification="Fast test spec",
            ),
            ModelSpec(
                model_id="fast_per_horizon_ratio",
                display_name="Fast Per-Horizon Ratio",
                algorithm_family="HistGradientBoostingRegressor x 24",
                strategy="per_horizon_24",
                target_mode="ratio",
                params={"max_iter": 20, "learning_rate": 0.1, "random_state": RANDOM_STATE},
                justification="Fast per-horizon test spec",
            ),
            ModelSpec(
                model_id="fast_direct_multioutput",
                display_name="Fast Direct 24-Output",
                algorithm_family="MultiOutputRegressor(HistGradientBoostingRegressor)",
                strategy="direct_multioutput_24d",
                target_mode="ratio",
                params={"max_iter": 20, "learning_rate": 0.1, "random_state": RANDOM_STATE},
                justification="Fast multi-output test spec",
            ),
        )

    def test_daily_origin_design_alignment_and_zero_missing(self) -> None:
        sub = self.train_pool.loc["2024-01-01":"2024-01-10"].copy()
        X_d, Y_d, meta = build_daily_origin_design(sub, target_col="target_ratio_to_causal_level")
        self.assertEqual(len(X_d), 10)
        self.assertEqual(Y_d.shape, (10, 24))
        self.assertFalse(X_d.isna().any().any())
        self.assertEqual(len(meta), 10)

    def test_per_horizon_and_daily_multioutput_round_trip(self) -> None:
        sub_tr = self.train_pool.loc["2024-01-01":"2024-03-31"].copy()
        sub_va = self.train_pool.loc["2024-04-01":"2024-04-05"].copy()
        cols = get_hourly_feature_cols()

        m_ph = PerHorizon24Forecaster(
            estimator_params={"max_iter": 15, "random_state": RANDOM_STATE}
        ).fit(sub_tr[cols], sub_tr["target_ratio_to_causal_level"])
        p_ph = m_ph.predict(sub_va[cols])
        self.assertEqual(len(p_ph), len(sub_va))
        self.assertTrue(np.isfinite(p_ph).all())

        m_mo = DailyMultiOutputForecaster(
            estimator_params={"max_iter": 15, "random_state": RANDOM_STATE}
        ).fit(sub_tr, target_col="target_ratio_to_causal_level")
        p_mo = m_mo.predict_hourly(sub_va)
        self.assertEqual(len(p_mo), len(sub_va))
        self.assertTrue(np.isfinite(p_mo).all())

    def test_phase06_cv_reproducibility_artifact_roundtrip_and_2025_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1 = run_phase06_gbdt_cv(
                engineered_path=self.eng_path,
                artifacts_dir=Path(tmp1) / "art",
                figures_dir=Path(tmp1) / "fig",
                specs=self.fast_specs,
                write_outputs=True,
            )
            r2 = run_phase06_gbdt_cv(
                engineered_path=self.eng_path,
                artifacts_dir=Path(tmp2) / "art",
                figures_dir=Path(tmp2) / "fig",
                specs=self.fast_specs,
                write_outputs=False,
            )

            self.assertTrue(r1["summary_payload"]["holdout_2025_untouched"])
            self.assertEqual(int((r1["oof_df"].index.year == 2025).sum()), 0)

            # Reproducibility with fixed seed
            pd.testing.assert_frame_equal(
                r1["oof_df"][[s.model_id for s in self.fast_specs]],
                r2["oof_df"][[s.model_id for s in self.fast_specs]],
            )

            # Check saved joblib model loads and predicts cleanly on training sample
            model_bundle = joblib.load(r1["output_paths"]["fast_hgbr_ratio"])
            self.assertEqual(model_bundle["train_pool_end"], "2024-12-31T23:00:00+05:30")
            sample_X = self.train_pool[model_bundle["feature_cols"]].iloc[:24]
            preds = model_bundle["estimator"].predict(sample_X)
            self.assertEqual(len(preds), 24)
            self.assertTrue(np.isfinite(preds).all())

            # Verify tracking files and figures exist
            for p in {**r1["output_paths"], **r1["figure_paths"]}.values():
                self.assertTrue(Path(p).exists(), f"Missing Phase 06 artifact {p}")


if __name__ == "__main__":
    unittest.main()
