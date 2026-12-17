"""Automated tests for Phase 05: Custom Expanding-Window Day-Ahead Cross-Validation."""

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

from src.config import PROCESSED_DATA_DIR  # noqa: E402
from src.utils.splitting import DEFAULT_CV_PERIODS_2024, DayAheadExpandingCV  # noqa: E402
from src.evaluation.validation_cv import load_engineered_dataset, run_phase05_cv  # noqa: E402


class TestPhase05ExpandingCV(unittest.TestCase):
    """Verify chronological invariants, gap cutoffs, horizon integrity, and CV pipeline."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.eng_path = PROCESSED_DATA_DIR / "engineered_features.parquet"
        cls.eng_df = load_engineered_dataset(cls.eng_path)
        cls.train_pool = cls.eng_df.loc[cls.eng_df["split"] == "train"].copy()

    def test_folds_preserve_strict_chronology_and_24h_horizon(self) -> None:
        cv = DayAheadExpandingCV(DEFAULT_CV_PERIODS_2024, issue_hour=23, min_train_days=180)
        self.assertEqual(cv.get_n_splits(), 6)

        folds_df = cv.folds_to_frame(self.train_pool)
        self.assertEqual(len(folds_df), 6)

        prev_n_train = 0
        prev_val_end = None
        for _, row in folds_df.iterrows():
            tr_end = pd.Timestamp(row["train_end"])
            first_issue = pd.Timestamp(row["first_issue_ts"])
            va_start = pd.Timestamp(row["val_start"])
            va_end = pd.Timestamp(row["val_end"])

            # Chronological causality and expanding training size
            self.assertLessEqual(tr_end, first_issue)
            self.assertLess(first_issue, va_start)
            self.assertGreater(row["n_train_rows"], prev_n_train)
            prev_n_train = row["n_train_rows"]

            # Complete 24-hour calendar days
            self.assertEqual(row["n_val_rows"] % 24, 0)
            self.assertEqual(row["forecast_horizon_hours"], 24)
            self.assertEqual(va_start.hour, 0)
            self.assertEqual(va_end.hour, 23)

            if prev_val_end is not None:
                self.assertGreater(va_start, prev_val_end)
            prev_val_end = va_end

    def test_earlier_issue_hour_enforces_causal_gap_between_train_and_val(self) -> None:
        cv_12 = DayAheadExpandingCV(DEFAULT_CV_PERIODS_2024, issue_hour=12, min_train_days=180)
        folds_df = cv_12.folds_to_frame(self.train_pool)
        for (_, row), (tr_pos, va_pos) in zip(folds_df.iterrows(), cv_12.split(self.train_pool)):
            self.assertEqual(row["gap_hours"], 11)
            tr_end = self.train_pool.index[tr_pos[-1]]
            va_start = self.train_pool.index[va_pos[0]]
            self.assertEqual(tr_end.hour, 12)
            self.assertEqual(va_start.hour, 0)
            self.assertEqual((va_start - tr_end), pd.Timedelta(hours=12))
            self.assertEqual(np.intersect1d(tr_pos, va_pos).size, 0)

    def test_overlapping_periods_rejected(self) -> None:
        bad_periods = (
            ("Bad 1", "2024-01-01", "2024-03-01"),
            ("Bad 2", "2024-03-01", "2024-04-30"),
        )
        cv = DayAheadExpandingCV(bad_periods, issue_hour=23, min_train_days=180)
        with self.assertRaises(ValueError):
            list(cv.split(self.train_pool))

    def test_cv_never_leaks_holdout_2025_and_produces_reproducible_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1 = run_phase05_cv(
                engineered_path=self.eng_path,
                artifacts_dir=Path(tmp1) / "art",
                figures_dir=Path(tmp1) / "fig",
                write_outputs=True,
            )
            r2 = run_phase05_cv(
                engineered_path=self.eng_path,
                artifacts_dir=Path(tmp2) / "art",
                figures_dir=Path(tmp2) / "fig",
                write_outputs=False,
            )

            # Confirm 2025 never appears in CV predictions or folds
            self.assertEqual(int((r1["oof_df"].index.year == 2025).sum()), 0)
            self.assertEqual(int((r1["oof_df"].index.year == 2024).sum()), 366 * 24)

            # Reproducibility
            pd.testing.assert_frame_equal(r1["fold_metrics_df"], r2["fold_metrics_df"])
            pd.testing.assert_frame_equal(r1["oof_df"], r2["oof_df"])

            for p in {**r1["output_paths"], **r1["figure_paths"]}.values():
                self.assertTrue(Path(p).exists(), f"Missing artifact {p}")


if __name__ == "__main__":
    unittest.main()
