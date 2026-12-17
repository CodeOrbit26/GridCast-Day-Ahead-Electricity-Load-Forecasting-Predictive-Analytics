"""Allowlisted, memory-bounded lazy loader and inference adapter for persisted model artifacts."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import APPROVED_MODEL_PATH, MODEL_VERSION, MODELS_DIR
from src.features.registry import MODEL_FEATURE_NAMES
from src.models.estimators import CANDIDATE_MODEL_SPECS, DailyMultiOutputForecaster, reconstruct_mw_prediction

from backend.app.schemas import MetricSnapshot, ModelArtifactSummary, ModelsResponse
from backend.app.services.analytics import get_verified_experiments_bundle

DEFAULT_MODEL_ID = "tuned_gbr_trial24"
MAX_LOADED_MODELS = 3


@dataclass(frozen=True)
class RegisteredArtifact:
    artifact_id: str
    filename: str
    model_id: str | None
    display_name: str
    artifact_role: str  # "forecasting_model" | "preprocessor_scaler"
    algorithm_family: str
    strategy: str
    target_mode: str | None
    is_default: bool
    is_inferable: bool
    description: str


def _build_artifact_catalog() -> dict[str, RegisteredArtifact]:
    items: list[RegisteredArtifact] = [
        RegisteredArtifact(
            artifact_id="tuned_gbr_trial24",
            filename=APPROVED_MODEL_PATH.name,
            model_id="tuned_gbr_trial24",
            display_name="Tuned Exact GBR (Trial #24)",
            artifact_role="forecasting_model",
            algorithm_family="GradientBoostingRegressor",
            strategy="global_pooled",
            target_mode="ratio",
            is_default=True,
            is_inferable=True,
            description="Approved champion model selected via 2024 expanding CV HPO (300 trees, depth 5, ratio target).",
        )
    ]

    for spec in CANDIDATE_MODEL_SPECS:
        items.append(
            RegisteredArtifact(
                artifact_id=spec.model_id,
                filename=f"phase06_{spec.model_id}.joblib",
                model_id=spec.model_id,
                display_name=spec.display_name,
                artifact_role="forecasting_model",
                algorithm_family=spec.algorithm_family,
                strategy=spec.strategy,
                target_mode=spec.target_mode,
                is_default=False,
                is_inferable=True,
                description=spec.justification,
            )
        )

    items.append(
        RegisteredArtifact(
            artifact_id="phase04_train_scaler",
            filename="phase04_train_scaler.joblib",
            model_id=None,
            display_name="Phase 04 Train-Only Feature Scaler",
            artifact_role="preprocessor_scaler",
            algorithm_family="StandardScaler Wrapper",
            strategy="preprocessing",
            target_mode=None,
            is_default=False,
            is_inferable=False,
            description=(
                "Training-split-only continuous feature scaler (used by linear Ridge benchmarks during CV/holdout; "
                "not a standalone forecasting estimator)."
            ),
        )
    )
    return {item.artifact_id: item for item in items}


ARTIFACT_CATALOG: dict[str, RegisteredArtifact] = _build_artifact_catalog()


class ModelRegistry:
    """Thread-safe bounded LRU cache for persisted ML models (safe under 512 MB hosting)."""

    def __init__(self, max_cached: int = MAX_LOADED_MODELS) -> None:
        self._max_cached = max_cached
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = Lock()

    def get_inferable_ids(self) -> set[str]:
        return {a.model_id for a in ARTIFACT_CATALOG.values() if a.is_inferable and a.model_id}

    def loaded_count(self) -> int:
        with self._lock:
            return len(self._cache)

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._cache

    def warmup_default(self) -> None:
        """Load only the lightweight approved model at startup (~1.1 MB / ~29 ms)."""
        self.load_model(DEFAULT_MODEL_ID)

    def load_model(self, model_id: str) -> dict[str, Any]:
        entry = ARTIFACT_CATALOG.get(model_id)
        if entry is None or not entry.is_inferable or entry.model_id is None:
            raise KeyError(f"Unsupported or non-inferable model_id: {model_id!r}")

        with self._lock:
            if model_id in self._cache:
                self._cache.move_to_end(model_id)
                return self._cache[model_id]

        artifact_path = MODELS_DIR / entry.filename
        if not artifact_path.exists():
            raise FileNotFoundError(f"Serialized artifact missing for model_id={model_id!r}")

        bundle = joblib.load(artifact_path)
        if not isinstance(bundle, dict) or "estimator" not in bundle:
            raise ValueError(f"Malformed model bundle schema for {model_id!r}")

        feature_cols = list(bundle.get("feature_cols") or [])
        if feature_cols != list(MODEL_FEATURE_NAMES):
            raise ValueError(f"Feature schema mismatch for model_id={model_id!r}")

        if "config" in bundle:
            cfg = bundle["config"]
            target_mode = str(cfg.get("target_mode", "ratio"))
            params = dict(cfg.get("params", {}))
            version = str(cfg.get("model_version", MODEL_VERSION))
        elif "spec" in bundle:
            spec = bundle["spec"]
            target_mode = str(spec.target_mode)
            params = dict(spec.params)
            version = f"phase06-{spec.model_id}-v1.0.0"
        else:
            raise ValueError(f"Missing 'config' or 'spec' metadata for {model_id!r}")

        loaded_record = {
            "meta": entry,
            "estimator": bundle["estimator"],
            "feature_cols": feature_cols,
            "target_mode": target_mode,
            "params": params,
            "model_version": version,
        }

        with self._lock:
            self._cache[model_id] = loaded_record
            self._cache.move_to_end(model_id)
            while len(self._cache) > self._max_cached:
                # Keep default approved model pinned unless cache max is 1
                evict_key = next((k for k in self._cache if k != DEFAULT_MODEL_ID), next(iter(self._cache)))
                self._cache.pop(evict_key, None)

        return loaded_record

    def predict_mw(self, model_id: str, feature_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
        """Run unified inference handling Phase 07, Phase 06 global/per-horizon, and 24-output models."""
        loaded = self.load_model(model_id)
        est = loaded["estimator"]
        cols = loaded["feature_cols"]
        target_mode = loaded["target_mode"]

        if isinstance(est, DailyMultiOutputForecaster):
            # Operational features are genuinely observed causal inputs; assign flag expected by design helper
            daily_input = feature_df[cols].copy()
            daily_input["is_observed"] = True
            raw_pred = est.predict_hourly(daily_input)
        else:
            raw_pred = est.predict(feature_df[cols])

        causal_level = feature_df["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")
        pred_mw = reconstruct_mw_prediction(
            raw_pred=raw_pred,
            target_mode=target_mode,
            causal_level_mw=causal_level,
        )
        return pred_mw, loaded

    def list_models_response(self) -> ModelsResponse:
        bundle = get_verified_experiments_bundle()
        p6_exp: pd.DataFrame = bundle["p6_exp"]
        p6_cv: pd.DataFrame = bundle["p6_cv"]
        p7_cfg: dict[str, Any] = bundle["p7_cfg"]
        p9_lb: pd.DataFrame = bundle["p9_lb"].set_index("model")

        spec_by_id = {s.model_id: s for s in CANDIDATE_MODEL_SPECS}
        summaries: list[ModelArtifactSummary] = []
        total_bytes = 0

        for entry in ARTIFACT_CATALOG.values():
            p = MODELS_DIR / entry.filename
            size_b = int(p.stat().st_size) if p.exists() else 0
            total_bytes += size_b

            params: dict[str, Any] = {}
            cv_secs: float | None = None
            full_secs: float | None = None
            cv_snap: MetricSnapshot | None = None
            test_snap: MetricSnapshot | None = None

            if entry.artifact_id == DEFAULT_MODEL_ID:
                params = dict(p7_cfg.get("params", {}))
                cv_secs = float(p7_cfg["cv_total_fit_seconds"])
                full_secs = float(p7_cfg["full_2023_2024_fit_seconds"])
                m24 = p7_cfg["cv_metrics"]
                cv_snap = MetricSnapshot(
                    mae_mw=float(m24["MAE (MW)"]),
                    rmse_mw=float(m24["RMSE (MW)"]),
                    mape_pct=float(m24["MAPE (%)"]),
                    wape_pct=float(m24["WAPE (%)"]),
                    smape_pct=float(m24["sMAPE (%)"]),
                    mbe_mw=float(m24["MBE (MW)"]),
                    r2=float(m24["R2"]),
                )
            elif entry.model_id and entry.model_id in spec_by_id:
                params = dict(spec_by_id[entry.model_id].params)
                if entry.model_id in p6_exp.index:
                    r_exp = p6_exp.loc[entry.model_id]
                    cv_secs = float(r_exp["cv_total_fit_seconds"])
                    full_secs = float(r_exp["full_train_fit_seconds"])
                if entry.model_id in p6_cv.index:
                    r_cv = p6_cv.loc[entry.model_id]
                    cv_snap = MetricSnapshot(
                        mae_mw=float(r_cv["MAE (MW)"]),
                        rmse_mw=float(r_cv["RMSE (MW)"]),
                        mape_pct=float(r_cv["MAPE (%)"]),
                        wape_pct=float(r_cv["WAPE (%)"]),
                        smape_pct=float(r_cv["sMAPE (%)"]),
                        mbe_mw=float(r_cv["MBE (MW)"]),
                        r2=float(r_cv["R2"]),
                    )

            if entry.model_id and entry.model_id in p9_lb.index:
                r_te = p9_lb.loc[entry.model_id]
                test_snap = MetricSnapshot(
                    mae_mw=float(r_te["MAE (MW)"]),
                    rmse_mw=float(r_te["RMSE (MW)"]),
                    mape_pct=float(r_te["MAPE (%)"]),
                    wape_pct=float(r_te["WAPE (%)"]),
                    smape_pct=float(r_te["sMAPE (%)"]),
                    mbe_mw=float(r_te["MBE (MW)"]),
                    r2=float(r_te["R2"]),
                )

            summaries.append(
                ModelArtifactSummary(
                    artifact_id=entry.artifact_id,
                    model_id=entry.model_id,
                    display_name=entry.display_name,
                    artifact_role=entry.artifact_role,  # type: ignore[arg-type]
                    algorithm_family=entry.algorithm_family,
                    strategy=entry.strategy,
                    target_mode=entry.target_mode,
                    size_kb=round(size_b / 1024.0, 1),
                    is_default=entry.is_default,
                    is_inferable=entry.is_inferable,
                    is_loaded=self.is_loaded(entry.artifact_id) if entry.is_inferable else False,
                    feature_count=len(MODEL_FEATURE_NAMES),
                    params=params,
                    cv_total_fit_seconds=cv_secs,
                    full_train_fit_seconds=full_secs,
                    metrics_2024_cv=cv_snap,
                    metrics_2025_test=test_snap,
                    description=entry.description,
                )
            )

        return ModelsResponse(
            default_model_id=DEFAULT_MODEL_ID,
            inferable_count=len(self.get_inferable_ids()),
            total_artifacts_count=len(summaries),
            total_storage_mb=round(total_bytes / (1024.0 * 1024.0), 2),
            max_cached_models=self._max_cached,
            models=summaries,
        )


MODEL_REGISTRY = ModelRegistry()
