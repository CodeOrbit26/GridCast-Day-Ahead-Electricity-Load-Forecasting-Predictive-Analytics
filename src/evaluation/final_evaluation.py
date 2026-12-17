"""Phase 09 final unbiased evaluation on untouched 2025 holdout and explainability suite."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import partial_dependence
from sklearn.linear_model import Ridge

from src.features.registry import FEATURE_REGISTRY, MODEL_FEATURE_NAMES
from src.config import (
    CLEAN_DEMAND_PARQUET_PATH,
    DEFAULT_ISSUE_HOUR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    SEASON_MAP,
    SEASON_ORDER,
    TARGET_COL,
    TEST_START,
    TIMEZONE,
    TRAIN_END,
    resolve_output_dirs,
)
from src.evaluation.metrics import (
    build_experiment_comparison_table,
    compute_regression_metrics,
)
from src.models.estimators import DailyMultiOutputForecaster, reconstruct_mw_prediction, target_column_for_mode
from src.evaluation.validation_cv import load_engineered_dataset

DAY_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

BASELINE_COLS_ORDER: tuple[str, ...] = (
    "seasonal_naive_daytype",
    "prev_day_same_hour",
    "prev_week_same_hour",
    "seasonal_naive_4wk_avg",
    "naive_persistence",
)

FEATURE_GROUPS: dict[str, list[str]] = {
    "Historical Load Ratios (5 cols)": [
        "rel_load_at_issue",
        "rel_load_prev_day_same_hour",
        "rel_load_lag_48h",
        "rel_load_prev_week_same_hour",
        "rel_load_latest_same_daytype",
    ],
    "Raw Historical & Rolling Load MW (20 cols)": [
        "load_at_issue_mw",
        "load_issue_minus_1h_mw",
        "load_issue_1h_change_mw",
        "load_prev_day_same_hour_mw",
        "load_lag_48h_mw",
        "load_lag_72h_mw",
        "load_prev_week_same_hour_mw",
        "load_lag_336h_mw",
        "load_same_hour_4wk_mean_mw",
        "load_latest_same_daytype_mw",
        "load_issue_roll24_mean_mw",
        "load_issue_roll24_std_mw",
        "load_issue_roll24_min_mw",
        "load_issue_roll24_max_mw",
        "load_issue_roll168_mean_mw",
        "load_issue_roll168_std_mw",
        "load_issue_roll168_min_mw",
        "load_issue_roll168_max_mw",
        "load_issue_roll30d_peak_mw",
        "load_hist_expanding_peak_mw",
    ],
    "Calendar, Weekday & Holidays (14 cols)": [
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
        "is_holiday",
        "prev_day_is_holiday",
        "next_day_is_holiday",
        "season_code",
        "is_season_winter",
        "is_season_summer",
        "is_season_monsoon",
        "is_season_post_monsoon",
    ],
    "Cyclical Encodings (8 cols)": [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
    ],
    "Pre-Issue Weather & Degree-Hours (15 cols)": [
        "temp_at_issue_c",
        "humidity_at_issue_pct",
        "temp_prev_day_same_hour_c",
        "humidity_prev_day_same_hour_pct",
        "temp_lag_168h_c",
        "temp_issue_roll24_mean_c",
        "temp_issue_roll24_max_c",
        "temp_issue_roll24_min_c",
        "temp_issue_roll24_range_c",
        "temp_issue_24h_delta_c",
        "humidity_issue_roll24_mean_pct",
        "cdh_prev_day_same_hour",
        "hdd_prev_day_same_hour",
        "cdh_issue_roll24_mean",
        "cdh_x_humidity_prev_day",
    ],
    "Forecast Horizon Indicator (1 col)": ["forecast_horizon_h"],
}


def _verify_complete_24h_test_days(test_df: pd.DataFrame, issue_hour: int = DEFAULT_ISSUE_HOUR) -> int:
    """Assert every calendar day in the 2025 holdout forms an intact 00:00..23:00 forecast block."""
    days = test_df.index.normalize().unique().sort_values()
    for d in days:
        sl = test_df.loc[test_df.index.normalize() == d]
        if len(sl) != 24 or list(sl.index.hour) != list(range(24)):
            raise ValueError(f"Holdout day {d.date()} is not an intact 24-hour 0..23 grid.")
        issue_ts = (d - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
        if issue_ts >= sl.index.min():
            raise ValueError(f"Operational origin {issue_ts} violates day-ahead boundary for {d.date()}.")
    return int(len(days))


def _summarize_slice(
    df: pd.DataFrame,
    pred_col: str = "tuned_gbr_trial24",
    actual_col: str = "actual_mw",
    baseline_col: str = "seasonal_naive_daytype",
    raw_gbdt_col: str = "hgbr_global_raw_mw",
) -> dict[str, Any]:
    """Compute standardized holdout metrics + tail error and baseline comparisons on one slice."""
    y = df[actual_col].to_numpy(dtype="float64")
    yhat = df[pred_col].to_numpy(dtype="float64")
    err = yhat - y
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mbe = float(np.mean(err))
    wape = float(np.sum(abs_err) / np.sum(np.abs(y)) * 100.0) if np.sum(np.abs(y)) > 0 else float("nan")
    mape = float(np.mean(abs_err / np.abs(y)) * 100.0) if np.all(y != 0) else float("nan")

    naive_mae = float(np.mean(np.abs(df[baseline_col].to_numpy(dtype="float64") - y)))
    raw_mae = float(np.mean(np.abs(df[raw_gbdt_col].to_numpy(dtype="float64") - y)))

    return {
        "n_hours": int(len(y)),
        "actual_mean_mw": round(float(np.mean(y)), 3),
        "pred_mean_mw": round(float(np.mean(yhat)), 3),
        "actual_max_mw": round(float(np.max(y)), 3),
        "MAE (MW)": round(mae, 3),
        "RMSE (MW)": round(rmse, 3),
        "MAPE (%)": round(mape, 3),
        "WAPE (%)": round(wape, 3),
        "MBE (MW)": round(mbe, 3),
        "P95 AbsErr (MW)": round(float(np.quantile(abs_err, 0.95)), 3),
        "Max AbsErr (MW)": round(float(np.max(abs_err)), 3),
        "Raw-MW HistGBR MAE (MW)": round(raw_mae, 3),
        "Seasonal Naive MAE (MW)": round(naive_mae, 3),
        "Gain vs Naive (%)": round(float((naive_mae - mae) / naive_mae * 100.0), 2) if naive_mae > 0 else float("nan"),
    }


def _grouped_slice_table(df: pd.DataFrame, group_col: str, order: list[Any] | tuple[Any, ...] | None = None) -> pd.DataFrame:
    """Group ``df`` by ``group_col`` and summarize cleanly using ``_summarize_slice``."""
    grouped = df.groupby(group_col, observed=False)
    keys = list(order) if order is not None else list(grouped.groups.keys())
    rows = []
    for k in keys:
        if k in grouped.groups:
            grp = grouped.get_group(k)
            if not grp.empty:
                rows.append({group_col: k, **_summarize_slice(grp)})
    return pd.DataFrame(rows)


def compute_mw_permutation_importance(
    estimator: Any,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    target_mode: str = "ratio",
    n_repeats: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute leakage-free MW-scale permutation importance on ``eval_df`` (observed rows)."""
    obs = eval_df.loc[eval_df["is_observed"]].copy()
    y_true = obs[TARGET_COL].to_numpy(dtype="float64")
    causal_lvl = obs["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")

    X = obs[feature_cols].copy()
    base_raw = estimator.predict(X)
    base_mw = reconstruct_mw_prediction(base_raw, target_mode=target_mode, causal_level_mw=causal_lvl)
    base_mae = float(np.mean(np.abs(base_mw - y_true)))
    base_rmse = float(np.sqrt(np.mean((base_mw - y_true) ** 2)))

    rng = np.random.default_rng(random_state)
    family_map = {spec.name: spec.family for spec in FEATURE_REGISTRY}
    rows: list[dict[str, Any]] = []

    X_np = X.to_numpy(dtype="float64", copy=True)
    n_rows = len(X_np)

    for j, col in enumerate(feature_cols):
        mae_deltas = np.empty(n_repeats, dtype="float64")
        rmse_deltas = np.empty(n_repeats, dtype="float64")
        orig_col = X_np[:, j].copy()
        for r in range(n_repeats):
            perm_idx = rng.permutation(n_rows)
            X_np[:, j] = orig_col[perm_idx]
            X_perm_df = pd.DataFrame(X_np, index=X.index, columns=feature_cols)
            perm_raw = estimator.predict(X_perm_df)
            perm_mw = reconstruct_mw_prediction(perm_raw, target_mode=target_mode, causal_level_mw=causal_lvl)
            mae_deltas[r] = float(np.mean(np.abs(perm_mw - y_true))) - base_mae
            rmse_deltas[r] = float(np.sqrt(np.mean((perm_mw - y_true) ** 2))) - base_rmse
        X_np[:, j] = orig_col

        rows.append(
            {
                "feature": col,
                "family": family_map.get(col, "Other"),
                "perm_mae_increase_mean_mw": round(float(np.mean(mae_deltas)), 4),
                "perm_mae_increase_std_mw": round(float(np.std(mae_deltas, ddof=1)), 4) if n_repeats > 1 else 0.0,
                "perm_rmse_increase_mean_mw": round(float(np.mean(rmse_deltas)), 4),
            }
        )

    out = pd.DataFrame(rows).sort_values("perm_mae_increase_mean_mw", ascending=False).reset_index(drop=True)
    if hasattr(estimator, "feature_importances_"):
        imp_map = dict(zip(feature_cols, estimator.feature_importances_))
        out["tree_impurity_importance"] = [round(float(imp_map[c]), 5) for c in out["feature"]]
    return out


def compute_group_permutation_importance(
    estimator: Any,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
    groups: dict[str, list[str]] | None = None,
    target_mode: str = "ratio",
    n_repeats: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Jointly permute correlated feature groups simultaneously to expose structural reliance."""
    obs = eval_df.loc[eval_df["is_observed"]].copy()
    y_true = obs[TARGET_COL].to_numpy(dtype="float64")
    causal_lvl = obs["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")
    X = obs[feature_cols].copy()

    base_mw = reconstruct_mw_prediction(estimator.predict(X), target_mode=target_mode, causal_level_mw=causal_lvl)
    base_mae = float(np.mean(np.abs(base_mw - y_true)))

    rng = np.random.default_rng(random_state)
    group_dict = groups or FEATURE_GROUPS
    rows: list[dict[str, Any]] = []

    for gname, gcols in group_dict.items():
        present = [c for c in gcols if c in feature_cols]
        if not present:
            continue
        deltas = np.empty(n_repeats, dtype="float64")
        for r in range(n_repeats):
            X_perm = X.copy()
            perm_idx = rng.permutation(len(X_perm))
            X_perm[present] = X_perm[present].iloc[perm_idx].to_numpy()
            perm_mw = reconstruct_mw_prediction(estimator.predict(X_perm), target_mode=target_mode, causal_level_mw=causal_lvl)
            deltas[r] = float(np.mean(np.abs(perm_mw - y_true))) - base_mae
        rows.append(
            {
                "feature_group": gname,
                "n_features": len(present),
                "group_perm_mae_increase_mw": round(float(np.mean(deltas)), 4),
                "group_perm_mae_std_mw": round(float(np.std(deltas, ddof=1)), 4) if n_repeats > 1 else 0.0,
            }
        )

    return pd.DataFrame(rows).sort_values("group_perm_mae_increase_mw", ascending=False).reset_index(drop=True)


def run_phase09_final_evaluation(
    engineered_path: Path | None = None,
    phase03_preds_path: Path | None = None,
    clean_path: Path | None = None,
    models_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    n_perm_repeats: int = 5,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Perform one-time frozen final model evaluation on the 2025 chronological holdout."""
    from src.utils.visualization import generate_phase09_final_visualizations

    dirs = resolve_output_dirs(
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        figures_subdir="final_evaluation",
        models_dir=MODELS_DIR if models_dir is None else models_dir,
    )
    m_dir = dirs["models"]
    out_reports = dirs["experiments"]
    out_proc = dirs["processed"]
    fig_dir = dirs["figures"]

    eng = load_engineered_dataset(path=engineered_path)
    train_pool = eng.loc[eng["split"] == "train"].copy()
    test_df = eng.loc[eng["split"] == "test"].copy()
    train_obs = train_pool.loc[train_pool["is_observed"]].copy()

    test_start_ts = pd.Timestamp(TEST_START, tz=TIMEZONE)
    train_end_ts = pd.Timestamp(TRAIN_END, tz=TIMEZONE)
    if train_pool.index.max() >= test_start_ts or test_df.index.min() < test_start_ts:
        raise ValueError("Chronological train/test partition violated in Phase 09.")
    n_test_days = _verify_complete_24h_test_days(test_df, issue_hour=issue_hour)

    # Verify frozen Phase 07 model bundle & strictly pre-2025 training bounds
    p7_bundle = joblib.load(m_dir / "phase07_best_tuned_model.joblib")
    p7_cfg = p7_bundle["config"]
    if pd.Timestamp(p7_cfg["train_pool_range"][1]) > train_end_ts:
        raise ValueError("Phase 07 model bundle violates 2024 training cutoff.")
    p7_est = p7_bundle["estimator"]
    feature_cols = list(p7_bundle["feature_cols"])

    p3_src = Path(phase03_preds_path) if phase03_preds_path is not None else (PROCESSED_DATA_DIR / "phase03_baseline_predictions_2025.parquet")
    p3_df = pd.read_parquet(p3_src).loc[test_df.index]

    preds_df = pd.DataFrame(
        {
            "actual_mw": test_df[TARGET_COL].to_numpy(dtype="float64"),
            "is_observed": test_df["is_observed"].to_numpy(dtype=bool),
            "hour": test_df["hour"].to_numpy(dtype=int),
            "forecast_horizon_h": test_df["forecast_horizon_h"].to_numpy(dtype=int),
            "day_of_week": test_df["day_of_week"].to_numpy(dtype=int),
            "weekday_name": [DAY_NAMES[int(d)] for d in test_df["day_of_week"]],
            "day_type": np.where(test_df["is_weekend"] == 1, "Weekend", "Weekday"),
            "month": test_df["month"].to_numpy(dtype=int),
            "season_name": [SEASON_MAP[int(m)] for m in test_df["month"]],
            "is_holiday": test_df["is_holiday"].to_numpy(dtype=int),
            "prev_day_is_holiday": test_df["prev_day_is_holiday"].to_numpy(dtype=int),
            "next_day_is_holiday": test_df["next_day_is_holiday"].to_numpy(dtype=int),
            "date": test_df.index.strftime("%Y-%m-%d"),
        },
        index=test_df.index,
    )

    for col in BASELINE_COLS_ORDER:
        preds_df[col] = p3_df[col].to_numpy(dtype="float64")

    # Add frozen linear Ridge references trained strictly on 2023-2024 observed rows with TrainOnlyFeatureScaler
    scaler_path = m_dir / "phase04_train_scaler.joblib"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        X_tr_scaled = scaler.transform(train_obs[feature_cols])
        X_te_scaled = scaler.transform(test_df[feature_cols])
        for ridge_name, mode in (("ridge_ratio", "ratio"), ("ridge_raw_mw", "raw_mw")):
            y_tr_r = train_obs[target_column_for_mode(mode)].to_numpy(dtype="float64")
            ridge = Ridge(alpha=10.0, random_state=RANDOM_STATE)
            ridge.fit(X_tr_scaled, y_tr_r)
            preds_df[ridge_name] = reconstruct_mw_prediction(
                ridge.predict(X_te_scaled),
                target_mode=mode,
                causal_level_mw=test_df["load_issue_roll24_mean_mw"],
            )

    # Evaluate frozen Phase 06 GBDT/RF models
    p6_specs_files = sorted(m_dir.glob("phase06_*.joblib"))
    for p6_path in p6_specs_files:
        b = joblib.load(p6_path)
        if pd.Timestamp(b["train_pool_end"]) > train_end_ts:
            raise ValueError(f"Frozen bundle {p6_path.name} exceeded 2024 training boundary.")
        spec = b["spec"]
        est = b["estimator"]
        raw = est.predict_hourly(test_df) if isinstance(est, DailyMultiOutputForecaster) else est.predict(test_df[b["feature_cols"]])
        preds_df[spec.model_id] = reconstruct_mw_prediction(
            raw_pred=raw,
            target_mode=spec.target_mode,
            causal_level_mw=test_df["load_issue_roll24_mean_mw"],
        )

    # Primary frozen tuned Phase 07 model
    preds_df["tuned_gbr_trial24"] = reconstruct_mw_prediction(
        raw_pred=p7_est.predict(test_df[feature_cols]),
        target_mode=p7_cfg["target_mode"],
        causal_level_mw=test_df["load_issue_roll24_mean_mw"],
    )

    model_cols_eval = [
        c
        for c in (
            "tuned_gbr_trial24",
            "hgbr_global_ratio_l2",
            "gbr_exact_global_ratio",
            "hgbr_global_ratio_l1",
            "hgbr_direct_multioutput_24d_ratio",
            "hgbr_global_raw_mw",
            "hgbr_per_horizon_24_ratio",
            "rf_global_ratio_ref",
            "ridge_raw_mw",
            "ridge_ratio",
            *BASELINE_COLS_ORDER,
        )
        if c in preds_df.columns
    ]

    leaderboard_df = build_experiment_comparison_table(
        preds_df, model_cols=model_cols_eval, reference_model="seasonal_naive_daytype"
    )

    # CV-to-Test Generalization Comparison
    cv_comp_rows: list[dict[str, Any]] = []
    p7_ba = pd.read_csv(out_reports / "phase07_before_after_comparison.csv")
    p6_cv = pd.read_csv(out_reports / "phase06_cv_comparison.csv")
    cv_lookup: dict[str, dict[str, float]] = {}
    for _, r in p6_cv.iterrows():
        cv_lookup[str(r["model"])] = r.to_dict()
    t24_cv = p7_ba.loc[p7_ba["label"].str.contains("Trial #24")].iloc[0].to_dict()
    cv_lookup["tuned_gbr_trial24"] = t24_cv

    for mid in (
        "tuned_gbr_trial24",
        "hgbr_global_ratio_l2",
        "gbr_exact_global_ratio",
        "hgbr_direct_multioutput_24d_ratio",
        "hgbr_global_raw_mw",
        "hgbr_per_horizon_24_ratio",
        "ridge_raw_mw",
        "seasonal_naive_daytype",
    ):
        if mid in leaderboard_df.index and mid in cv_lookup:
            te_row = leaderboard_df.loc[mid]
            cv_row = cv_lookup[mid]
            cv_comp_rows.append(
                {
                    "model": mid,
                    "CV_2024_MAE": float(cv_row["MAE (MW)"]),
                    "Test_2025_MAE": float(te_row["MAE (MW)"]),
                    "MAE_Shift_MW": round(float(te_row["MAE (MW)"]) - float(cv_row["MAE (MW)"]), 3),
                    "CV_2024_WAPE": float(cv_row["WAPE (%)"]),
                    "Test_2025_WAPE": float(te_row["WAPE (%)"]),
                    "WAPE_Shift_pct": round(float(te_row["WAPE (%)"]) - float(cv_row["WAPE (%)"]), 3),
                    "CV_2024_MBE": float(cv_row["MBE (MW)"]),
                    "Test_2025_MBE": float(te_row["MBE (MW)"]),
                    "CV_2024_R2": float(cv_row["R2"]),
                    "Test_2025_R2": float(te_row["R2"]),
                }
            )
    cv_vs_test_df = pd.DataFrame(cv_comp_rows)

    # Observed holdout breakdown for primary model
    obs = preds_df.loc[preds_df["is_observed"]].copy()
    obs["error_mw"] = obs["tuned_gbr_trial24"] - obs["actual_mw"]
    obs["abs_error_mw"] = obs["error_mw"].abs()
    obs["holiday_status"] = np.select(
        [obs["is_holiday"] == 1, obs["prev_day_is_holiday"] == 1, obs["next_day_is_holiday"] == 1],
        ["Holiday", "Day-After-Holiday", "Day-Before-Holiday"],
        default="Regular Day",
    )

    q10, q90, q95 = obs["actual_mw"].quantile([0.10, 0.90, 0.95])
    obs["demand_regime"] = np.select(
        [obs["actual_mw"] <= q10, obs["actual_mw"] >= q95, obs["actual_mw"] >= q90],
        ["Low (<=P10)", "Extreme Peak (>=P95)", "High Peak (P90-P95)"],
        default="Mid-Range (P10-P90)",
    )
    obs["diurnal_window"] = np.select(
        [obs["hour"].between(1, 5), obs["hour"].between(7, 10), obs["hour"].between(18, 22)],
        ["Night Trough (01-05h)", "Morning Ramp (07-10h)", "Evening Peak (18-22h)"],
        default="Daytime Transition",
    )

    horizon_df = _grouped_slice_table(obs, "forecast_horizon_h", order=list(range(1, 25)))
    horizon_df["hour"] = horizon_df["forecast_horizon_h"] - 1
    month_df = _grouped_slice_table(obs, "month", order=list(range(1, 13)))
    season_df = _grouped_slice_table(obs, "season_name", order=SEASON_ORDER)
    weekday_df = _grouped_slice_table(obs, "weekday_name", order=DAY_NAMES)
    daytype_df = _grouped_slice_table(obs, "day_type", order=("Weekday", "Weekend"))
    holiday_df = _grouped_slice_table(obs, "holiday_status", order=("Regular Day", "Day-Before-Holiday", "Holiday", "Day-After-Holiday"))
    regime_df = _grouped_slice_table(obs, "demand_regime", order=("Low (<=P10)", "Mid-Range (P10-P90)", "High Peak (P90-P95)", "Extreme Peak (>=P95)"))
    diurnal_df = _grouped_slice_table(obs, "diurnal_window", order=("Night Trough (01-05h)", "Morning Ramp (07-10h)", "Daytime Transition", "Evening Peak (18-22h)"))

    # Daily Peak Load Accuracy, Timing Accuracy & Daily Stability (365 test days)
    hist_train_peak = float(train_obs[TARGET_COL].max())
    above_peak = obs.loc[obs["actual_mw"] > hist_train_peak]
    peak_exceed_summary = (
        {
            "n_hours": int(len(above_peak)),
            "train_peak_mw": round(hist_train_peak, 2),
            "test_max_mw": round(float(above_peak["actual_mw"].max()), 2),
            "tuned_gbr_mae_mw": round(float(above_peak["abs_error_mw"].mean()), 3),
            "tuned_gbr_mbe_mw": round(float(above_peak["error_mw"].mean()), 3),
            "raw_hgbr_mae_mw": round(float(np.abs(above_peak["hgbr_global_raw_mw"] - above_peak["actual_mw"]).mean()), 3),
            "raw_hgbr_mbe_mw": round(float((above_peak["hgbr_global_raw_mw"] - above_peak["actual_mw"]).mean()), 3),
            "naive_mae_mw": round(float(np.abs(above_peak["seasonal_naive_daytype"] - above_peak["actual_mw"]).mean()), 3),
        }
        if not above_peak.empty
        else {"n_hours": 0, "train_peak_mw": round(hist_train_peak, 2)}
    )

    daily_rows: list[dict[str, Any]] = []
    for d_str, grp in obs.groupby("date"):
        stats = _summarize_slice(grp)
        idx_a = grp["actual_mw"].idxmax()
        idx_p = grp["tuned_gbr_trial24"].idxmax()
        act_pk = float(grp.loc[idx_a, "actual_mw"])
        pred_pk = float(grp.loc[idx_p, "tuned_gbr_trial24"])
        act_pk_h = int(idx_a.hour)
        pred_pk_h = int(idx_p.hour)
        daily_rows.append(
            {
                "date": d_str,
                "season": str(grp["season_name"].iloc[0]),
                "weekday": str(grp["weekday_name"].iloc[0]),
                "is_holiday": int(grp["is_holiday"].max()),
                "actual_peak_mw": round(act_pk, 2),
                "pred_peak_mw": round(pred_pk, 2),
                "peak_mag_err_mw": round(pred_pk - act_pk, 2),
                "abs_peak_mag_err_mw": round(abs(pred_pk - act_pk), 2),
                "actual_peak_hour": act_pk_h,
                "pred_peak_hour": pred_pk_h,
                "abs_peak_hour_diff": abs(pred_pk_h - act_pk_h),
                **stats,
            }
        )
    daily_2025_df = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)

    stability_stats = {
        "n_test_days": int(len(daily_2025_df)),
        "daily_mae_mean_mw": round(float(daily_2025_df["MAE (MW)"].mean()), 3),
        "daily_mae_std_mw": round(float(daily_2025_df["MAE (MW)"].std(ddof=1)), 3),
        "daily_mae_median_mw": round(float(daily_2025_df["MAE (MW)"].median()), 3),
        "daily_mae_iqr_mw": round(float(daily_2025_df["MAE (MW)"].quantile(0.75) - daily_2025_df["MAE (MW)"].quantile(0.25)), 3),
        "daily_mae_p90_mw": round(float(daily_2025_df["MAE (MW)"].quantile(0.90)), 3),
        "daily_mae_p95_mw": round(float(daily_2025_df["MAE (MW)"].quantile(0.95)), 3),
        "daily_mae_min_mw": round(float(daily_2025_df["MAE (MW)"].min()), 3),
        "daily_mae_max_mw": round(float(daily_2025_df["MAE (MW)"].max()), 3),
        "pct_days_mae_le_15mw": round(float((daily_2025_df["MAE (MW)"] <= 15.0).mean() * 100.0), 2),
        "pct_days_mae_le_20mw": round(float((daily_2025_df["MAE (MW)"] <= 20.0).mean() * 100.0), 2),
        "daily_peak_mag_mae_mw": round(float(daily_2025_df["abs_peak_mag_err_mw"].mean()), 3),
        "daily_peak_mag_mbe_mw": round(float(daily_2025_df["peak_mag_err_mw"].mean()), 3),
        "peak_hour_exact_match_pct": round(float((daily_2025_df["abs_peak_hour_diff"] == 0).mean() * 100.0), 2),
        "peak_hour_within_1h_pct": round(float((daily_2025_df["abs_peak_hour_diff"] <= 1).mean() * 100.0), 2),
    }

    # Explainability Suite
    shap_installed = importlib.util.find_spec("shap") is not None
    perm_2025_df = compute_mw_permutation_importance(
        p7_est, test_df, feature_cols, target_mode="ratio", n_repeats=n_perm_repeats, random_state=RANDOM_STATE
    )
    perm_2024_df = compute_mw_permutation_importance(
        p7_est,
        train_pool.loc["2024"],
        feature_cols,
        target_mode="ratio",
        n_repeats=n_perm_repeats,
        random_state=RANDOM_STATE,
    ).rename(columns={"perm_mae_increase_mean_mw": "cv_2024_perm_mae_mw"})[["feature", "cv_2024_perm_mae_mw"]]

    # Period-by-period seasonal permutation importances on 2025
    test_seasons = pd.Series([SEASON_MAP[int(m)] for m in test_df["month"]], index=test_df.index)
    seasonal_perm_dfs = {}
    for sname in SEASON_ORDER:
        sub_s = test_df.loc[test_seasons == sname]
        s_perm = compute_mw_permutation_importance(
            p7_est, sub_s, feature_cols, target_mode="ratio", n_repeats=n_perm_repeats, random_state=RANDOM_STATE
        )
        seasonal_perm_dfs[sname] = s_perm[["feature", "perm_mae_increase_mean_mw"]].rename(
            columns={"perm_mae_increase_mean_mw": f"{sname}_perm_mae_mw"}
        )

    perm_periods_df = perm_2025_df.merge(perm_2024_df, on="feature", how="left")
    for sname in SEASON_ORDER:
        perm_periods_df = perm_periods_df.merge(seasonal_perm_dfs[sname], on="feature", how="left")

    # Spearman rank consistency across 2025 seasons vs full 2025 & 2024 vs 2025
    rank_corrs = {
        "spearman_2024_vs_2025": round(float(spearmanr(perm_periods_df["cv_2024_perm_mae_mw"], perm_periods_df["perm_mae_increase_mean_mw"]).statistic), 4)
    }
    for sname in SEASON_ORDER:
        rho = spearmanr(perm_periods_df["perm_mae_increase_mean_mw"], perm_periods_df[f"{sname}_perm_mae_mw"]).statistic
        rank_corrs[f"spearman_2025_vs_{sname}"] = round(float(rho), 4)

    group_perm_df = compute_group_permutation_importance(
        p7_est, test_df, feature_cols, groups=FEATURE_GROUPS, target_mode="ratio", n_repeats=n_perm_repeats, random_state=RANDOM_STATE
    )

    # Also compute seasonal group importance shift across 4 seasons of 2025
    seasonal_group_rows: list[dict[str, Any]] = []
    for sname in SEASON_ORDER:
        sub_s = test_df.loc[test_seasons == sname]
        sg = compute_group_permutation_importance(
            p7_est, sub_s, feature_cols, groups=FEATURE_GROUPS, target_mode="ratio", n_repeats=max(3, n_perm_repeats - 2), random_state=RANDOM_STATE
        )
        sg["season"] = sname
        seasonal_group_rows.append(sg)
    seasonal_group_df = pd.concat(seasonal_group_rows, ignore_index=True)

    # Key Feature Interactions via 2D Partial Dependence on Trial #24 ratio predictions
    X_te_obs = test_df.loc[test_df["is_observed"], feature_cols].astype("float64")
    pdp_shape = partial_dependence(
        p7_est,
        X_te_obs,
        features=["rel_load_prev_day_same_hour", "rel_load_latest_same_daytype"],
        grid_resolution=12,
        method="brute",
    )
    pdp_hour_temp = partial_dependence(
        p7_est,
        X_te_obs,
        features=["hour", "temp_at_issue_c"],
        grid_resolution=12,
        method="brute",
    )
    interaction_summary = {
        "rel_prev_day_x_same_daytype_grid_range": [
            round(float(np.min(pdp_shape["average"])), 4),
            round(float(np.max(pdp_shape["average"])), 4),
        ],
        "hour_x_temp_at_issue_grid_range": [
            round(float(np.min(pdp_hour_temp["average"])), 4),
            round(float(np.max(pdp_hour_temp["average"])), 4),
        ],
    }

    figure_paths: dict[str, str] = {}
    if write_outputs:
        out_proc.mkdir(parents=True, exist_ok=True)
        out_reports.mkdir(parents=True, exist_ok=True)
        preds_df.to_parquet(out_proc / "phase09_final_test_predictions_2025.parquet")
        leaderboard_df.to_csv(out_reports / "phase09_test_leaderboard_2025.csv")
        cv_vs_test_df.to_csv(out_reports / "phase09_cv_vs_test_generalization.csv", index=False)
        horizon_df.to_csv(out_reports / "phase09_test_horizon_metrics.csv", index=False)
        month_df.to_csv(out_reports / "phase09_test_monthly_metrics.csv", index=False)
        season_df.to_csv(out_reports / "phase09_test_seasonal_metrics.csv", index=False)
        weekday_df.to_csv(out_reports / "phase09_test_weekday_metrics.csv", index=False)
        daytype_df.to_csv(out_reports / "phase09_test_daytype_metrics.csv", index=False)
        holiday_df.to_csv(out_reports / "phase09_test_holiday_metrics.csv", index=False)
        regime_df.to_csv(out_reports / "phase09_test_peak_regimes.csv", index=False)
        diurnal_df.to_csv(out_reports / "phase09_test_diurnal_windows.csv", index=False)
        daily_2025_df.to_csv(out_reports / "phase09_test_daily_metrics_2025.csv", index=False)
        perm_periods_df.to_csv(out_reports / "phase09_permutation_importance_periods.csv", index=False)
        group_perm_df.to_csv(out_reports / "phase09_group_permutation_importance_2025.csv", index=False)
        seasonal_group_df.to_csv(out_reports / "phase09_seasonal_group_importance_2025.csv", index=False)

        figure_paths = generate_phase09_final_visualizations(
            obs_df=obs,
            leaderboard_df=leaderboard_df,
            cv_vs_test_df=cv_vs_test_df,
            horizon_df=horizon_df,
            month_df=month_df,
            daily_2025_df=daily_2025_df,
            perm_periods_df=perm_periods_df,
            group_perm_df=group_perm_df,
            pdp_shape=pdp_shape,
            pdp_hour_temp=pdp_hour_temp,
            figures_dir=fig_dir,
        )

        primary_metrics = compute_regression_metrics(obs["actual_mw"], obs["tuned_gbr_trial24"])
        naive_metrics = compute_regression_metrics(obs["actual_mw"], obs["seasonal_naive_daytype"])
        summary_payload = {
            "evaluation_status": "ONE-TIME FINAL HOLDOUT EVALUATION COMPLETED (CONFIGURATION FROZEN PRIOR TO TEST)",
            "selected_model": "tuned_gbr_trial24",
            "frozen_config": p7_cfg,
            "test_window": {
                "start": str(test_df.index.min()),
                "end": str(test_df.index.max()),
                "n_days": n_test_days,
                "total_hours": int(len(test_df)),
                "observed_hours": int(len(obs)),
                "imputed_hours_excluded_from_metrics": int((~preds_df["is_observed"]).sum()),
            },
            "final_test_metrics_tuned_best": primary_metrics,
            "best_baseline_test_metrics": naive_metrics,
            "improvement_vs_best_baseline": {
                "mae_reduction_mw": round(naive_metrics["MAE (MW)"] - primary_metrics["MAE (MW)"], 3),
                "mae_reduction_pct": round((naive_metrics["MAE (MW)"] - primary_metrics["MAE (MW)"]) / naive_metrics["MAE (MW)"] * 100.0, 2),
                "rmse_reduction_pct": round((naive_metrics["RMSE (MW)"] - primary_metrics["RMSE (MW)"]) / naive_metrics["RMSE (MW)"] * 100.0, 2),
            },
            "stability_stats": stability_stats,
            "peak_exceedance_2025_vs_2024": peak_exceed_summary,
            "explainability": {
                "shap_compatible_in_env": shap_installed,
                "methods_used": [
                    "Tree Impurity Feature Importances (.feature_importances_)",
                    "Out-of-Sample MW Permutation Importance (individual & correlated-family group permutation)",
                    "Period-by-Period Seasonal Rank Stability (Spearman rho across Winter/Summer/Monsoon/Post-monsoon & 2024 vs 2025)",
                    "2D Partial Dependence Interactions",
                ],
                "top_5_perm_features": perm_2025_df.head(5)[["feature", "perm_mae_increase_mean_mw", "tree_impurity_importance"]].to_dict(orient="records"),
                "zero_or_least_impact_count_le_0": int((perm_2025_df["perm_mae_increase_mean_mw"] <= 0.0).sum()),
                "group_importance_2025": group_perm_df.to_dict(orient="records"),
                "importance_rank_correlations": rank_corrs,
                "interaction_summary": interaction_summary,
            },
            "figure_paths": figure_paths,
        }
        (out_reports / "phase09_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    else:
        summary_payload = {}

    return {
        "preds_df": preds_df,
        "obs_df": obs,
        "leaderboard_df": leaderboard_df,
        "cv_vs_test_df": cv_vs_test_df,
        "horizon_df": horizon_df,
        "month_df": month_df,
        "season_df": season_df,
        "weekday_df": weekday_df,
        "daytype_df": daytype_df,
        "holiday_df": holiday_df,
        "regime_df": regime_df,
        "diurnal_df": diurnal_df,
        "daily_2025_df": daily_2025_df,
        "stability_stats": stability_stats,
        "peak_exceed_summary": peak_exceed_summary,
        "perm_periods_df": perm_periods_df,
        "group_perm_df": group_perm_df,
        "seasonal_group_df": seasonal_group_df,
        "rank_corrs": rank_corrs,
        "summary_payload": summary_payload,
        "figure_paths": figure_paths,
    }
