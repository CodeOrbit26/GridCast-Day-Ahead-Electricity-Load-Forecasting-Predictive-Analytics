"""Automated tests for Phase 10: Production Implementation & CLI Application."""

from __future__ import annotations

import json
import subprocess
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

from src.features.registry import MODEL_FEATURE_NAMES  # noqa: E402
from src.config import RAW_DEMAND_PATH, TIMEZONE  # noqa: E402
from src.forecasting.pipeline import (  # noqa: E402
    DataValidationError,
    ForecastOutputError,
    InsufficientHistoryError,
    ModelLoadError,
    ingest_and_validate_history,
    load_approved_model,
    parse_target_date,
    predict_day_ahead,
    validate_forecast_output,
)


class TestPhase10ProductionForecasting(unittest.TestCase):
    """Comprehensive verification for validation, features, model loading, CLI, and reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = pd.read_csv(RAW_DEMAND_PATH)

    def test_valid_data_ingestion_and_approved_model_loading(self) -> None:
        target_day = parse_target_date("2025-07-05")
        clean_df, meta = ingest_and_validate_history(
            input_path=RAW_DEMAND_PATH,
            target_day=target_day,
        )
        self.assertEqual(meta["validation"]["status"], "PASS")
        self.assertLessEqual(clean_df.index.max(), pd.Timestamp("2025-07-04 23:00:00", tz=TIMEZONE))
        self.assertFalse(clean_df["demand_mw"].isna().any())

        model_info = load_approved_model()
        self.assertEqual(list(model_info["feature_cols"]), list(MODEL_FEATURE_NAMES))
        self.assertTrue(len(model_info["model_sha256"]) == 64)
        self.assertIn("trial24", model_info["model_version"])

    def test_rejects_missing_inputs_and_invalid_model_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=tmp_dir / "nonexistent.csv")

            with self.assertRaises(ModelLoadError):
                load_approved_model(model_path=tmp_dir / "missing_model.joblib")

            bad_bundle = tmp_dir / "bad_model.joblib"
            joblib.dump({"unexpected": 123}, bad_bundle)
            with self.assertRaises(ModelLoadError):
                load_approved_model(model_path=bad_bundle)

            with self.assertRaises(DataValidationError):
                parse_target_date("15-07-2025")  # Not ISO YYYY-MM-DD

    def test_rejects_missing_columns_and_physical_anomalies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            slice_df = self.raw_df.tail(900).copy()

            # Missing required column
            bad_col_csv = tmp_dir / "missing_col.csv"
            slice_df.drop(columns=["temperature_c"]).to_csv(bad_col_csv, index=False)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=bad_col_csv)

            # Negative demand
            neg_csv = tmp_dir / "negative_demand.csv"
            neg_df = slice_df.copy()
            neg_df.iloc[10, neg_df.columns.get_loc("demand_mw")] = -5.0
            neg_df.to_csv(neg_csv, index=False)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=neg_csv)

            # Implausible temperature (> 55C)
            hot_csv = tmp_dir / "bad_temp.csv"
            hot_df = slice_df.copy()
            hot_df.iloc[5, hot_df.columns.get_loc("temperature_c")] = 88.0
            hot_df.to_csv(hot_csv, index=False)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=hot_csv)

    def test_rejects_invalid_duplicate_and_gapped_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            slice_df = self.raw_df.tail(900).copy()

            # Invalid timestamp string
            bad_ts_csv = tmp_dir / "bad_ts.csv"
            bad_ts_df = slice_df.copy()
            bad_ts_df.iloc[0, bad_ts_df.columns.get_loc("timestamp")] = "not-a-timestamp"
            bad_ts_df.to_csv(bad_ts_csv, index=False)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=bad_ts_csv)

            # Duplicate timestamp
            dup_csv = tmp_dir / "dup_ts.csv"
            dup_df = pd.concat([slice_df, slice_df.iloc[[50]]], ignore_index=True)
            dup_df.to_csv(dup_csv, index=False)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=dup_csv)

            # Missing timestamp row creating hourly gap
            gap_csv = tmp_dir / "gap_ts.csv"
            gap_df = slice_df.drop(index=slice_df.index[50]).copy()
            gap_df.to_csv(gap_csv, index=False)
            with self.assertRaises(DataValidationError):
                ingest_and_validate_history(input_path=gap_csv)

    def test_rejects_insufficient_or_stale_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Short CSV (< 720 hours)
            short_csv = tmp_dir / "short.csv"
            self.raw_df.tail(200).to_csv(short_csv, index=False)
            with self.assertRaises(InsufficientHistoryError):
                predict_day_ahead("2026-01-01", input_path=short_csv, write_outputs=False, enable_stream_log=False)

            # Stale history ending on 2025-12-31 while requesting 2026-01-05 (issue_ts 2026-01-04 23:00 missing)
            with self.assertRaises(InsufficientHistoryError):
                predict_day_ahead("2026-01-05", input_path=RAW_DEMAND_PATH, write_outputs=False, enable_stream_log=False)

            # Trailing 24h telemetry blackout (last 24 hours all NaN) must be rejected
            blackout_csv = tmp_dir / "blackout.csv"
            blk_df = self.raw_df.tail(900).copy()
            blk_df.iloc[-24:, blk_df.columns.get_loc("demand_mw")] = np.nan
            blk_df.to_csv(blackout_csv, index=False)
            with self.assertRaises(InsufficientHistoryError):
                predict_day_ahead("2026-01-01", input_path=blackout_csv, write_outputs=False, enable_stream_log=False)

    def test_parquet_reingestion_preserves_imputed_count_and_holiday_override(self) -> None:
        clean_pq = PROJECT_ROOT / "data" / "processed" / "regional_demand_hourly_clean.parquet"
        clean_df, meta = ingest_and_validate_history(
            input_path=clean_pq,
            target_day=parse_target_date("2026-01-01"),
        )
        self.assertEqual(meta["imputed_hours_in_history"], 52)
        self.assertEqual(int(clean_df["is_demand_imputed"].sum()), 52)

        res = predict_day_ahead(
            forecast_date="2026-01-01",
            input_path=clean_pq,
            mark_target_holiday=True,
            write_outputs=False,
            enable_stream_log=False,
        )
        self.assertTrue((res["forecast_df"]["is_holiday"] == 1).all())

    def test_leakage_free_features_and_reproducible_24h_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            r1 = predict_day_ahead(
                forecast_date="2025-07-05",
                output_path=tmp_dir / "f1.csv",
                log_path=tmp_dir / "run.log",
                enable_stream_log=False,
                write_outputs=True,
            )
            r2 = predict_day_ahead(
                forecast_date="2025-07-05",
                output_path=tmp_dir / "f2.csv",
                log_path=tmp_dir / "run.log",
                enable_stream_log=False,
                write_outputs=True,
            )

            # Exact 24-hour shape & reproducibility
            df1, df2 = r1["forecast_df"], r2["forecast_df"]
            self.assertEqual(len(df1), 24)
            self.assertEqual(list(df1["hour"]), list(range(24)))
            self.assertEqual(r1["features"].shape, (24, 63))
            self.assertFalse(r1["features"].isna().any().any())
            np.testing.assert_allclose(
                df1["predicted_demand_mw"].to_numpy(),
                df2["predicted_demand_mw"].to_numpy(),
                atol=0.0,
            )

            # Mutating future 2025-07-05..2025-12-31 demand and weather in input CSV changes NOTHING
            mut_csv = tmp_dir / "mutated_future.csv"
            mut_df = self.raw_df.copy()
            fut_mask = mut_df["timestamp"] >= "2025-07-05 00:00:00"
            mut_df.loc[fut_mask, "demand_mw"] = 999.0
            mut_df.loc[fut_mask, "temperature_c"] = 50.0
            mut_df.to_csv(mut_csv, index=False)

            r_mut = predict_day_ahead(
                forecast_date="2025-07-05",
                input_path=mut_csv,
                write_outputs=False,
                enable_stream_log=False,
            )
            np.testing.assert_allclose(
                df1["predicted_demand_mw"].to_numpy(),
                r_mut["forecast_df"]["predicted_demand_mw"].to_numpy(),
                atol=0.0,
            )

            # Files and metadata persisted cleanly
            self.assertTrue((tmp_dir / "f1.csv").exists())
            meta_file = tmp_dir / "f1_metadata.json"
            self.assertTrue(meta_file.exists())
            meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta_json["forecast_summary"]["n_hours"], 24)
            self.assertTrue((tmp_dir / "run.log").exists())

    def test_24h_output_validator_catches_bad_predictions(self) -> None:
        res = predict_day_ahead("2026-01-01", write_outputs=False, enable_stream_log=False)
        valid_df = res["forecast_df"]
        target_day = parse_target_date("2026-01-01")
        summary = validate_forecast_output(valid_df, target_day=target_day)
        self.assertEqual(summary["status"], "PASS")

        # Truncated (<24 rows) must fail
        with self.assertRaises(ForecastOutputError):
            validate_forecast_output(valid_df.iloc[:23].copy(), target_day=target_day)

        # NaN forecast must fail
        nan_df = valid_df.copy()
        nan_df.loc[0, "predicted_demand_mw"] = np.nan
        with self.assertRaises(ForecastOutputError):
            validate_forecast_output(nan_df, target_day=target_day)

        # Implausible negative prediction must fail
        neg_df = valid_df.copy()
        neg_df.loc[5, "predicted_demand_mw"] = -12.0
        with self.assertRaises(ForecastOutputError):
            validate_forecast_output(neg_df, target_day=target_day)

    def test_cli_python_module_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "cli_forecast_2026_01_01.csv"
            log_file = Path(tmp) / "cli.log"

            proc_pred = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.forecasting",
                    "predict",
                    "--date",
                    "2026-01-01",
                    "--output",
                    str(out_csv),
                    "--log-file",
                    str(log_file),
                    "--quiet",
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_pred.returncode, 0, msg=proc_pred.stderr)
            self.assertTrue(out_csv.exists())
            loaded_csv = pd.read_csv(out_csv)
            self.assertEqual(len(loaded_csv), 24)
            self.assertIn("predicted_demand_mw", loaded_csv.columns)
            self.assertIn("model_version", loaded_csv.columns)

            proc_val = subprocess.run(
                [sys.executable, "-m", "src.forecasting", "validate", "--date", "2026-01-01"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_val.returncode, 0, msg=proc_val.stderr)
            self.assertEqual(json.loads(proc_val.stdout)["status"], "PASS")

            proc_info = subprocess.run(
                [sys.executable, "-m", "src.forecasting", "model-info"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_info.returncode, 0, msg=proc_info.stderr)
            self.assertIn("trial24", json.loads(proc_info.stdout)["model_version"])


if __name__ == "__main__":
    unittest.main()
