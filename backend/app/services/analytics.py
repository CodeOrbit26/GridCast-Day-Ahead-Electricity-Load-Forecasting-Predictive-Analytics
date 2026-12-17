"""Read-only analytics service loading verified Phase 06–09 experiment artifacts."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any, Literal

import pandas as pd

from src.config import EXPERIMENTS_DIR
from src.models.baselines import MODEL_DISPLAY_NAMES
from src.models.estimators import CANDIDATE_MODEL_SPECS

from backend.app.schemas import (
    AttributionBucket,
    ErrorAnalysisResponse,
    ErrorSlicePoint,
    GeneralizationRow,
    LeaderboardEntry,
    MetricSnapshot,
    MetricsResponse,
    WorstDayCase,
)

MONTH_NAMES: tuple[str, ...] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

DISPLAY_NAME_MAP: dict[str, str] = {
    "tuned_gbr_trial24": "Tuned Exact GBR (Trial #24)",
    "ridge_raw_mw": "Ridge Linear (Raw MW)",
    "ridge_ratio": "Ridge Linear (Ratio)",
    **{spec.model_id: spec.display_name for spec in CANDIDATE_MODEL_SPECS},
    **MODEL_DISPLAY_NAMES,
}

ALGORITHM_FAMILY_MAP: dict[str, str] = {
    "tuned_gbr_trial24": "GradientBoostingRegressor",
    "ridge_raw_mw": "Ridge",
    "ridge_ratio": "Ridge",
    **{spec.model_id: spec.algorithm_family for spec in CANDIDATE_MODEL_SPECS},
    "seasonal_naive_daytype": "Heuristic Baseline",
    "prev_day_same_hour": "Heuristic Baseline",
    "prev_week_same_hour": "Heuristic Baseline",
    "seasonal_naive_4wk_avg": "Heuristic Baseline",
    "naive_persistence": "Heuristic Baseline",
}


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _snapshot_from_dict(d: dict[str, Any]) -> MetricSnapshot:
    return MetricSnapshot(
        mae_mw=float(d["MAE (MW)"]),
        rmse_mw=float(d["RMSE (MW)"]),
        mape_pct=_safe_float(d.get("MAPE (%)")),
        wape_pct=float(d["WAPE (%)"]),
        smape_pct=_safe_float(d.get("sMAPE (%)")),
        mbe_mw=float(d["MBE (MW)"]),
        r2=float(d["R2"]),
    )


@lru_cache(maxsize=1)
def get_verified_experiments_bundle() -> dict[str, Any]:
    """Load and cache Phase 06 experiments, Phase 07 config, and Phase 09 leaderboard."""
    p6_exp = pd.read_csv(EXPERIMENTS_DIR / "phase06_experiments.csv").set_index("model_id")
    p6_cv = pd.read_csv(EXPERIMENTS_DIR / "phase06_cv_comparison.csv").set_index("model")
    p7_cfg = json.loads((EXPERIMENTS_DIR / "phase07_best_config.json").read_text(encoding="utf-8"))
    p9_lb = pd.read_csv(EXPERIMENTS_DIR / "phase09_test_leaderboard_2025.csv")
    p9_gen = pd.read_csv(EXPERIMENTS_DIR / "phase09_cv_vs_test_generalization.csv")
    p9_sum = json.loads((EXPERIMENTS_DIR / "phase09_summary.json").read_text(encoding="utf-8"))
    return {
        "p6_exp": p6_exp,
        "p6_cv": p6_cv,
        "p7_cfg": p7_cfg,
        "p9_lb": p9_lb,
        "p9_gen": p9_gen,
        "p9_sum": p9_sum,
    }


def _classify_category(model_id: str) -> Literal["approved", "gradient_boosting", "random_forest", "linear", "baseline"]:
    if model_id == "tuned_gbr_trial24":
        return "approved"
    if model_id.startswith(("gbr_", "hgbr_")):
        return "gradient_boosting"
    if model_id.startswith("rf_"):
        return "random_forest"
    if model_id.startswith("ridge_"):
        return "linear"
    return "baseline"


def build_metrics_response(inferable_ids: set[str]) -> MetricsResponse:
    """Return verified 2025 holdout leaderboard paired with 2024 CV metrics and fit timings."""
    bundle = get_verified_experiments_bundle()
    p6_exp: pd.DataFrame = bundle["p6_exp"]
    p6_cv: pd.DataFrame = bundle["p6_cv"]
    p7_cfg: dict[str, Any] = bundle["p7_cfg"]
    p9_lb: pd.DataFrame = bundle["p9_lb"]
    p9_gen: pd.DataFrame = bundle["p9_gen"]

    spec_by_id = {s.model_id: s for s in CANDIDATE_MODEL_SPECS}

    leaderboard: list[LeaderboardEntry] = []
    for idx, row in enumerate(p9_lb.to_dict(orient="records"), start=1):
        mid = str(row["model"])
        cv_mae: float | None = None
        cv_fit: float | None = None
        full_fit: float | None = None
        target_mode: str | None = None

        if mid == "tuned_gbr_trial24":
            cv_mae = _safe_float(p7_cfg["cv_metrics"]["MAE (MW)"])
            cv_fit = _safe_float(p7_cfg.get("cv_total_fit_seconds"))
            full_fit = _safe_float(p7_cfg.get("full_2023_2024_fit_seconds"))
            target_mode = str(p7_cfg.get("target_mode", "ratio"))
        else:
            if mid in p6_exp.index:
                exp_row = p6_exp.loc[mid]
                cv_fit = _safe_float(exp_row.get("cv_total_fit_seconds"))
                full_fit = _safe_float(exp_row.get("full_train_fit_seconds"))
                target_mode = str(exp_row.get("target_mode"))
            elif mid in spec_by_id:
                target_mode = spec_by_id[mid].target_mode
            elif mid == "ridge_raw_mw":
                target_mode = "raw_mw"
            elif mid == "ridge_ratio":
                target_mode = "ratio"

            if mid in p6_cv.index:
                cv_mae = _safe_float(p6_cv.loc[mid, "MAE (MW)"])

        leaderboard.append(
            LeaderboardEntry(
                rank=idx,
                model_id=mid,
                display_name=DISPLAY_NAME_MAP.get(mid, mid),
                category=_classify_category(mid),
                algorithm_family=ALGORITHM_FAMILY_MAP.get(mid, "Model"),
                target_mode=target_mode,
                is_inferable=(mid in inferable_ids),
                mae_mw=float(row["MAE (MW)"]),
                rmse_mw=float(row["RMSE (MW)"]),
                mape_pct=_safe_float(row.get("MAPE (%)")),
                wape_pct=float(row["WAPE (%)"]),
                smape_pct=_safe_float(row.get("sMAPE (%)")),
                mbe_mw=float(row["MBE (MW)"]),
                r2=float(row["R2"]),
                delta_mae_vs_baseline_mw=_safe_float(row.get("Delta MAE vs Ref (MW)")),
                mae_gain_vs_baseline_pct=_safe_float(row.get("MAE Gain vs Ref (%)")),
                cv_2024_mae_mw=cv_mae,
                cv_total_fit_seconds=cv_fit,
                full_train_fit_seconds=full_fit,
            )
        )

    generalization = [
        GeneralizationRow(
            model=str(r["model"]),
            cv_2024_mae=float(r["CV_2024_MAE"]),
            test_2025_mae=float(r["Test_2025_MAE"]),
            mae_shift_mw=float(r["MAE_Shift_MW"]),
            cv_2024_wape=float(r["CV_2024_WAPE"]),
            test_2025_wape=float(r["Test_2025_WAPE"]),
            wape_shift_pct=float(r["WAPE_Shift_pct"]),
            cv_2024_mbe=float(r["CV_2024_MBE"]),
            test_2025_mbe=float(r["Test_2025_MBE"]),
            cv_2024_r2=float(r["CV_2024_R2"]),
            test_2025_r2=float(r["Test_2025_R2"]),
        )
        for r in p9_gen.to_dict(orient="records")
    ]

    return MetricsResponse(
        evaluation_window_2025="2025-01-01 to 2025-12-31 (8,745 observed hours across 365 days)",
        evaluation_window_2024_cv="2024-01-01 to 2024-12-31 (8,774 observed hours across 6 expanding folds)",
        reference_baseline="seasonal_naive_daytype",
        leaderboard=leaderboard,
        generalization=generalization,
    )


def _rows_to_slice_points(
    df: pd.DataFrame,
    label_col: str,
    label_formatter: Any = None,
) -> list[ErrorSlicePoint]:
    points: list[ErrorSlicePoint] = []
    for idx, row in enumerate(df.to_dict(orient="records")):
        raw_lbl = row[label_col]
        lbl = label_formatter(raw_lbl) if label_formatter else str(raw_lbl)
        points.append(
            ErrorSlicePoint(
                label=lbl,
                order_key=idx,
                n_hours=int(row["n_hours"]),
                actual_mean_mw=_safe_float(row.get("actual_mean_mw")),
                pred_mean_mw=_safe_float(row.get("pred_mean_mw")),
                mae_mw=float(row["MAE (MW)"]),
                rmse_mw=float(row["RMSE (MW)"]),
                mape_pct=_safe_float(row.get("MAPE (%)")),
                wape_pct=float(row["WAPE (%)"]),
                mbe_mw=float(row["MBE (MW)"]),
                p95_abs_err_mw=_safe_float(row.get("P95 AbsErr (MW)")),
                max_abs_err_mw=_safe_float(row.get("Max AbsErr (MW)")),
                baseline_mae_mw=_safe_float(row.get("Seasonal Naive MAE (MW)")),
                gain_vs_baseline_pct=_safe_float(row.get("Gain vs Naive (%)")),
            )
        )
    return points


@lru_cache(maxsize=2)
def get_error_analysis(dataset: Literal["cv2024", "test2025"] = "cv2024") -> ErrorAnalysisResponse:
    """Load verified Phase 08 (2024 CV OOF) or Phase 09 (2025 Holdout) error breakdowns."""
    p8_sum = json.loads((EXPERIMENTS_DIR / "phase08_error_summary.json").read_text(encoding="utf-8"))
    p9_sum = json.loads((EXPERIMENTS_DIR / "phase09_summary.json").read_text(encoding="utf-8"))

    worst_df = pd.read_csv(EXPERIMENTS_DIR / "phase08_worst_days_case_studies.csv")
    attr_df = pd.read_csv(EXPERIMENTS_DIR / "phase08_extreme_error_attribution.csv")

    if dataset == "cv2024":
        hor_df = pd.read_csv(EXPERIMENTS_DIR / "phase08_error_by_horizon.csv")
        wk_df = pd.read_csv(EXPERIMENTS_DIR / "phase08_error_by_weekday.csv")
        mo_df = pd.read_csv(EXPERIMENTS_DIR / "phase08_error_by_month.csv")
        reg_df = pd.read_csv(EXPERIMENTS_DIR / "phase08_error_by_demand_regime.csv")
        scope_desc = str(p8_sum["evaluation_scope"])
        overall = _snapshot_from_dict(p8_sum["overall_metrics_tuned_best"])
        worst_days_title = "Worst-Performing Forecast Days (2024 Expanding CV Case Studies)"
        worst_days = [
            WorstDayCase(
                date=str(r["date"]),
                fold_id=int(r["fold_id"]),
                season=str(r["season"]),
                weekday=str(r["weekday"]),
                is_holiday=int(r["is_holiday"]),
                mae_mw=float(r["MAE (MW)"]),
                wape_pct=float(r["WAPE (%)"]),
                mbe_mw=float(r["MBE (MW)"]),
                max_abs_err_mw=float(r["Max AbsErr (MW)"]),
                daily_temp_delta_c=_safe_float(r["daily_temp_delta_c"]),
                day_load_jump_mw=_safe_float(r["day_load_jump_mw"]),
                actual_peak_mw=_safe_float(r.get("actual_max_mw")),
                pred_peak_mw=None,
                failure_category=str(r["failure_category"]),
                proven_evidence=str(r["proven_evidence"]),
            )
            for r in worst_df.to_dict(orient="records")
        ]
    else:
        hor_df = pd.read_csv(EXPERIMENTS_DIR / "phase09_test_horizon_metrics.csv")
        wk_df = pd.read_csv(EXPERIMENTS_DIR / "phase09_test_weekday_metrics.csv")
        mo_df = pd.read_csv(EXPERIMENTS_DIR / "phase09_test_monthly_metrics.csv")
        reg_df = pd.read_csv(EXPERIMENTS_DIR / "phase09_test_peak_regimes.csv")
        daily_2025_df = pd.read_csv(EXPERIMENTS_DIR / "phase09_test_daily_metrics_2025.csv")
        top12_2025 = daily_2025_df.sort_values("MAE (MW)", ascending=False).head(12)
        scope_desc = "2025 Untouched Holdout Evaluation — Frozen Tuned Exact GBR Trial #24 (8,745 observed hours)"
        overall = _snapshot_from_dict(p9_sum["final_test_metrics_tuned_best"])
        worst_days_title = "Worst-Performing Forecast Days (2025 Holdout Daily Verification)"
        worst_days = [
            WorstDayCase(
                date=str(r["date"]),
                fold_id=None,
                season=str(r["season"]),
                weekday=str(r["weekday"]),
                is_holiday=int(r["is_holiday"]),
                mae_mw=float(r["MAE (MW)"]),
                wape_pct=float(r["WAPE (%)"]),
                mbe_mw=float(r["MBE (MW)"]),
                max_abs_err_mw=float(r["Max AbsErr (MW)"]),
                daily_temp_delta_c=None,
                day_load_jump_mw=None,
                actual_peak_mw=_safe_float(r["actual_peak_mw"]),
                pred_peak_mw=_safe_float(r["pred_peak_mw"]),
                failure_category="Holdout Daily Variance (Weather Delta Unavailable in Phase 09 Table)",
                proven_evidence=(
                    f"Actual peak {float(r['actual_peak_mw']):.1f} MW at {int(r['actual_peak_hour']):02d}:00 vs. "
                    f"predicted {float(r['pred_peak_mw']):.1f} MW at {int(r['pred_peak_hour']):02d}:00 "
                    f"(MBE {float(r['MBE (MW)']):+.2f} MW, vs. baseline MAE {float(r['Seasonal Naive MAE (MW)']):.2f} MW)."
                ),
            )
            for r in top12_2025.to_dict(orient="records")
        ]

    by_hour = _rows_to_slice_points(
        hor_df.sort_values("hour"),
        "hour",
        label_formatter=lambda h: f"{int(h):02d}:00",
    )
    by_horizon = _rows_to_slice_points(
        hor_df.sort_values("forecast_horizon_h"),
        "forecast_horizon_h",
        label_formatter=lambda h: f"h+{int(h)}",
    )
    by_weekday = _rows_to_slice_points(wk_df, "weekday_name")
    by_month = _rows_to_slice_points(
        mo_df.sort_values("month"),
        "month",
        label_formatter=lambda m: MONTH_NAMES[int(m) - 1],
    )
    by_regime = _rows_to_slice_points(reg_df, "demand_regime")

    attribution = [
        AttributionBucket(
            threshold_mw=int(r["threshold_mw"]),
            total_severe_hours=int(r["total_severe_hours"]),
            driver_bucket=str(r["driver_bucket"]),
            count_hours=int(r["count_hours"]),
            share_pct=float(r["share_pct"]),
        )
        for r in attr_df.to_dict(orient="records")
    ]

    return ErrorAnalysisResponse(
        dataset=dataset,
        scope_description=scope_desc,
        overall_metrics=overall,
        by_hour=by_hour,
        by_horizon=by_horizon,
        by_weekday=by_weekday,
        by_month=by_month,
        by_demand_regime=by_regime,
        peak_exceedance_2025=p9_sum.get("peak_exceedance_2025_vs_2024"),
        worst_days_title=worst_days_title,
        worst_days=worst_days,
        attribution_scope_note="Audit-verified driver decomposition computed strictly on 2024 Expanding CV OOF errors (holdout-clean).",
        extreme_error_attribution_2024=attribution,
    )
