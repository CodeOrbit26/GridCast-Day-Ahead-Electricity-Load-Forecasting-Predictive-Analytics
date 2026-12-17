"""Automated FastAPI integration, leakage, schema, and path-redaction tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import app  # noqa: E402
from backend.app.schemas import ForecastRequest  # noqa: E402
from backend.app.security import FORECAST_RATE_LIMITER, sanitize_error_detail  # noqa: E402
from backend.app.services.forecaster import run_day_ahead_forecast_service  # noqa: E402
from backend.app.services.model_registry import DEFAULT_MODEL_ID, MODEL_REGISTRY  # noqa: E402


class TestBackendAPI(unittest.TestCase):
    """Verify all REST endpoints, 8 persisted models, leakage isolation, and path safety."""

    @classmethod
    def setUpClass(cls) -> None:
        MODEL_REGISTRY.warmup_default()
        FORECAST_RATE_LIMITER.reset()
        cls.client = TestClient(app)

    def setUp(self) -> None:
        FORECAST_RATE_LIMITER.reset()

    def test_health_and_models_expose_no_filesystem_paths(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(r_health.headers.get("x-frame-options"), "DENY")
        health = r_health.json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["default_model_id"], DEFAULT_MODEL_ID)
        self.assertTrue(health["default_model_loaded"])
        self.assertEqual(health["inferable_models_count"], 8)
        self.assertEqual(health["total_artifacts_count"], 9)
        self.assertEqual(health["dataset_rows"], 26304)

        r_models = self.client.get("/api/models")
        self.assertEqual(r_models.status_code, 200)
        models_payload = r_models.json()
        self.assertEqual(models_payload["inferable_count"], 8)
        self.assertEqual(models_payload["total_artifacts_count"], 9)
        body_str = json.dumps(models_payload)
        self.assertNotIn("/Users/", body_str)
        self.assertNotIn("C:\\", body_str)

    def test_metrics_and_error_analysis_endpoints_match_verified_artifacts(self) -> None:
        r_metrics = self.client.get("/api/metrics")
        self.assertEqual(r_metrics.status_code, 200)
        metrics = r_metrics.json()
        self.assertEqual(len(metrics["leaderboard"]), 15)
        top = metrics["leaderboard"][0]
        self.assertEqual(top["model_id"], "tuned_gbr_trial24")
        self.assertAlmostEqual(top["mae_mw"], 11.874, places=3)

        for dataset in ("cv2024", "test2025"):
            r_err = self.client.get(f"/api/analysis/errors?dataset={dataset}")
            self.assertEqual(r_err.status_code, 200)
            err = r_err.json()
            self.assertEqual(err["dataset"], dataset)
            self.assertEqual(len(err["by_hour"]), 24)
            self.assertEqual(len(err["by_horizon"]), 24)
            self.assertEqual(len(err["by_weekday"]), 7)
            self.assertEqual(len(err["by_month"]), 12)
            self.assertEqual(len(err["by_demand_regime"]), 4)
            self.assertGreaterEqual(len(err["worst_days"]), 10)
            self.assertGreaterEqual(len(err["extreme_error_attribution_2024"]), 6)
            if dataset == "test2025":
                self.assertIsNone(err["worst_days"][0]["fold_id"])
                self.assertIsNone(err["worst_days"][0]["daily_temp_delta_c"])
            else:
                self.assertIsNotNone(err["worst_days"][0]["fold_id"])

    def test_post_forecast_all_models_including_multioutput_and_raw_mw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Patch FORECASTS_DIR so history list reads/writes safely inside tmp_dir without mutating repo reports
            with patch("backend.app.services.forecaster.FORECASTS_DIR", tmp_dir), patch(
                "backend.app.services.history.FORECASTS_DIR", tmp_dir
            ):
                for mid in ("tuned_gbr_trial24", "hgbr_global_raw_mw", "hgbr_direct_multioutput_24d_ratio"):
                    res = self.client.post(
                        "/api/forecast",
                        json={"forecast_date": "2026-01-01", "model_id": mid, "issue_hour": 23, "is_holiday": False},
                    )
                    self.assertEqual(res.status_code, 200, msg=f"{mid}: {res.text}")
                    data = res.json()
                    self.assertEqual(data["model_id"], mid)
                    self.assertEqual(len(data["predictions"]), 24)
                    self.assertEqual([p["hour"] for p in data["predictions"]], list(range(24)))
                    self.assertEqual(data["summary"]["status"], "PASS")
                    self.assertNotIn("/Users/", json.dumps(data))

                r_hist = self.client.get("/api/forecast/history")
                self.assertEqual(r_hist.status_code, 200)
                hist = r_hist.json()
                self.assertEqual(hist["total"], 3)

                first_id = hist["items"][0]["forecast_id"]
                r_detail = self.client.get(f"/api/forecast/history/{first_id}")
                self.assertEqual(r_detail.status_code, 200)
                self.assertEqual(len(r_detail.json()["predictions"]), 24)

    def test_post_forecast_validation_errors_and_strict_cutoff_no_future_leakage(self) -> None:
        # Invalid date format -> 422 Pydantic validation
        r_bad_fmt = self.client.post("/api/forecast", json={"forecast_date": "01-01-2026"})
        self.assertEqual(r_bad_fmt.status_code, 422)

        # Date beyond available pre-issue history -> 400
        r_future = self.client.post("/api/forecast", json={"forecast_date": "2026-01-05"})
        self.assertEqual(r_future.status_code, 400)

        # Unknown model -> 400
        r_bad_model = self.client.post("/api/forecast", json={"forecast_date": "2026-01-01", "model_id": "nonexistent_model"})
        self.assertEqual(r_bad_model.status_code, 400)

        # Verify historical replay date strictly ignores realized day-D observations (zero future leakage)
        with tempfile.TemporaryDirectory() as tmp:
            req = ForecastRequest(forecast_date="2025-07-15", model_id="tuned_gbr_trial24", issue_hour=23)
            res = run_day_ahead_forecast_service(req, forecasts_dir=Path(tmp), write_outputs=False)
            self.assertEqual(res.history_end, "2025-07-14T23:00:00+05:30")
            self.assertEqual(res.issue_timestamp, "2025-07-14T23:00:00+05:30")
            self.assertEqual(len(res.predictions), 24)

        # Invalid history id path traversal check -> 400
        r_trav = self.client.get("/api/forecast/history/bad..id")
        self.assertEqual(r_trav.status_code, 400)

        # Path sanitizer strips local directories cleanly
        redacted = sanitize_error_detail("Missing artifact: /Users/abhay/secret/model.joblib")
        self.assertNotIn("/Users/", redacted)
        self.assertIn("<server-path>", redacted)

    def test_forecast_rate_limit_enforced_with_429_and_retry_after(self) -> None:
        with patch.object(FORECAST_RATE_LIMITER, "max_requests", 2):
            FORECAST_RATE_LIMITER.reset()
            for _ in range(2):
                r_ok = self.client.post("/api/forecast", json={"forecast_date": "2026-01-05"})
                self.assertEqual(r_ok.status_code, 400)  # domain error after rate check
            r_limited = self.client.post("/api/forecast", json={"forecast_date": "2026-01-05"})
            self.assertEqual(r_limited.status_code, 429)
            self.assertIn("Retry-After", r_limited.headers)


if __name__ == "__main__":
    unittest.main()
