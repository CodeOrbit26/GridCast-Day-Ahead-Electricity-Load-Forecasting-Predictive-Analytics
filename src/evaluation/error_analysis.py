"""Phase 08 comprehensive error analysis strictly on 2024 expanding CV out-of-fold predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DEMAND_PARQUET_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    SEASON_MAP,
    SEASON_ORDER,
    TEST_START,
    TIMEZONE,
    TRAIN_END,
    resolve_output_dirs,
)
from src.evaluation.metrics import compute_regression_metrics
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


def _summarize_error_group(
    group_df: pd.DataFrame,
    actual_col: str = "actual_mw",
    pred_col: str = "tuned_best_mw",
    untuned_col: str = "untuned_hgbr_mw",
    raw_gbdt_col: str = "hgbr_global_raw_mw",
    baseline_col: str = "seasonal_naive_daytype",
) -> dict[str, Any]:
    """Compute standardized accuracy, bias, peak tail, and baseline comparison stats for one slice."""
    y = group_df[actual_col].to_numpy(dtype="float64")
    yhat = group_df[pred_col].to_numpy(dtype="float64")
    err = yhat - y
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mbe = float(np.mean(err))
    wape = float(np.sum(abs_err) / np.sum(np.abs(y)) * 100.0) if np.sum(np.abs(y)) > 0 else float("nan")
    mape = float(np.mean(abs_err / np.abs(y)) * 100.0) if np.all(y != 0) else float("nan")

    unt_mae = float(np.mean(np.abs(group_df[untuned_col].to_numpy(dtype="float64") - y)))
    raw_mae = float(np.mean(np.abs(group_df[raw_gbdt_col].to_numpy(dtype="float64") - y)))
    naive_mae = float(np.mean(np.abs(group_df[baseline_col].to_numpy(dtype="float64") - y)))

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
        "Untuned HistGBR MAE (MW)": round(unt_mae, 3),
        "Raw-MW HistGBR MAE (MW)": round(raw_mae, 3),
        "Seasonal Naive MAE (MW)": round(naive_mae, 3),
        "Gain vs Naive (%)": round(float((naive_mae - mae) / naive_mae * 100.0), 2) if naive_mae > 0 else float("nan"),
    }


def _grouped_table(
    df: pd.DataFrame,
    group_col: str,
    order: list[Any] | tuple[Any, ...] | None = None,
) -> pd.DataFrame:
    """Apply ``_summarize_error_group`` cleanly across categories of ``group_col``."""
    rows: list[dict[str, Any]] = []
    grouped = df.groupby(group_col, observed=False)
    keys = list(order) if order is not None else list(grouped.groups.keys())
    for k in keys:
        if k not in grouped.groups:
            continue
        grp = grouped.get_group(k)
        if grp.empty:
            continue
        rec = {group_col: k, **_summarize_error_group(grp)}
        rows.append(rec)
    return pd.DataFrame(rows)


def build_error_analysis_frame(
    phase07_oof_path: Path | None = None,
    phase06_oof_path: Path | None = None,
    engineered_path: Path | None = None,
    clean_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble enriched 2024 CV error frame (observed hours + full 8,784-hour frame).

    Enforces strict holdout isolation: raises ValueError if any prediction timestamp reaches TEST_START.
    """
    p7_src = Path(phase07_oof_path) if phase07_oof_path is not None else (PROCESSED_DATA_DIR / "phase07_tuned_cv_predictions_2024.parquet")
    p6_src = Path(phase06_oof_path) if phase06_oof_path is not None else (PROCESSED_DATA_DIR / "phase06_cv_predictions_2024.parquet")
    cln_src = Path(clean_path) if clean_path is not None else CLEAN_DEMAND_PARQUET_PATH

    p7 = pd.read_parquet(p7_src)
    p6 = pd.read_parquet(p6_src)
    eng = load_engineered_dataset(path=engineered_path)
    cln = pd.read_parquet(cln_src)

    test_cutoff = pd.Timestamp(TEST_START, tz=TIMEZONE)
    train_end_ts = pd.Timestamp(TRAIN_END, tz=TIMEZONE)
    if p7.index.max() >= test_cutoff or p6.index.max() >= test_cutoff:
        raise ValueError("Holdout leakage violation: CV predictions intersect 2025 test split.")

    # Restrict feature/clean joins strictly to <= TRAIN_END so 2025 is never read into Phase 08
    eng_24 = eng.loc[p7.index].copy()
    cln_pre = cln.loc[cln.index <= train_end_ts].copy()
    if cln_pre.index.max() >= test_cutoff:
        raise ValueError("Holdout leakage violation while loading pre-2025 clean table.")

    df = p7.join(eng_24[[c for c in eng_24.columns if c not in p7.columns]])
    for col in ("seasonal_naive_daytype", "prev_day_same_hour", "prev_week_same_hour", "hgbr_global_raw_mw", "hgbr_per_horizon_24_ratio"):
        df[col] = p6.loc[df.index, col]

    # Attach 2024 realized weather (post-hoc diagnostic ONLY) and upstream D-1 / D-7 imputation flags
    df["temp_actual_c"] = cln_pre.loc[df.index, "temperature_c"]
    df["humidity_actual_pct"] = cln_pre.loc[df.index, "humidity_pct"]
    df["is_demand_outlier_iqr"] = cln_pre.loc[df.index, "is_demand_outlier_iqr"].astype(bool)
    df["is_demand_outlier_hourly_z"] = cln_pre.loc[df.index, "is_demand_outlier_hourly_z"].astype(bool)
    df["prev_day_imputed"] = cln_pre["is_demand_imputed"].shift(24).loc[df.index].astype("boolean").fillna(False).to_numpy(dtype=bool)
    df["prev_week_imputed"] = cln_pre["is_demand_imputed"].shift(168).loc[df.index].astype("boolean").fillna(False).to_numpy(dtype=bool)

    df["temp_prev_day_diff_c"] = df["temp_actual_c"] - df["temp_prev_day_same_hour_c"]
    df["hum_prev_day_diff_pct"] = df["humidity_actual_pct"] - df["humidity_prev_day_same_hour_pct"]
    df["daily_temp_mean_c"] = df["temp_actual_c"].groupby(df.index.date).transform("mean")
    df["daily_temp_diff_vs_prev24h_c"] = df["daily_temp_mean_c"] - df["temp_issue_roll24_mean_c"]

    df["error_mw"] = df["tuned_best_mw"] - df["actual_mw"]
    df["abs_error_mw"] = df["error_mw"].abs()
    df["pct_error_pct"] = (df["error_mw"] / df["actual_mw"]) * 100.0
    df["abs_pct_error_pct"] = df["pct_error_pct"].abs()
    df["untuned_error_mw"] = df["untuned_hgbr_mw"] - df["actual_mw"]
    df["raw_gbdt_error_mw"] = df["hgbr_global_raw_mw"] - df["actual_mw"]
    df["naive_error_mw"] = df["seasonal_naive_daytype"] - df["actual_mw"]

    df["weekday_name"] = [DAY_NAMES[int(d)] for d in df["day_of_week"]]
    df["day_type"] = np.where(df["is_weekend"] == 1, "Weekend", "Weekday")
    df["season_name"] = [SEASON_MAP[int(m)] for m in df["month"]]
    df["holiday_status"] = np.select(
        [df["is_holiday"] == 1, df["prev_day_is_holiday"] == 1, df["next_day_is_holiday"] == 1],
        ["Holiday", "Day-After-Holiday", "Day-Before-Holiday"],
        default="Regular Day",
    )
    df["date"] = pd.Index(df.index.strftime("%Y-%m-%d"))

    df["demand_24h_delta_mw"] = df["actual_mw"] - df["load_prev_day_same_hour_mw"]
    df["demand_168h_delta_mw"] = df["actual_mw"] - df["load_prev_week_same_hour_mw"]
    df["demand_1h_ramp_mw"] = cln_pre["demand_mw"].diff().loc[df.index]

    obs = df.loc[df["is_observed"]].copy()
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

    shock_bins = [-30.0, -2.5, -1.0, 1.0, 2.5, 30.0]
    shock_labels = ["<= -2.5C Cooling", "(-2.5, -1.0]C", "(-1.0, +1.0]C Calm", "(+1.0, +2.5]C", "> +2.5C Warming"]
    obs["temp_shock_bin"] = pd.cut(
        obs["temp_prev_day_diff_c"], bins=shock_bins, labels=shock_labels, include_lowest=True
    ).astype(str)

    return obs, df


def _classify_worst_day_cause(row: pd.Series) -> tuple[str, str, str]:
    """Separate verified quantitative evidence from candidate hypotheses for a single day."""
    proven_parts: list[str] = []
    hypotheses: list[str] = []

    if int(row["is_holiday"]) == 1:
        tag = "Holiday Calendar Abstraction"
        proven_parts.append(
            f"Target day has is_holiday=1 while binary holiday flag (0.32% model importance) applies a uniform average discount; model over-forecasted by MBE={row['MBE (MW)']:+.2f} MW."
        )
        hypotheses.append("Specific festival/public-holiday regional shutdown magnitude exceeds the annual holiday average.")
    elif int(row["prev_day_is_holiday"]) == 1:
        tag = "Post-Holiday Rebound & Level Lag"
        proven_parts.append(
            f"D-1 was a holiday (prev_day_is_holiday=1), keeping causal level load_issue_roll24_mean_mw at {row['causal_level_mw']:.1f} MW while actual load rebounded to {row['actual_mean_mw']:.1f} MW (MBE={row['MBE (MW)']:+.2f} MW)."
        )
        hypotheses.append("Commercial/industrial restart amplitude after major multi-day or mid-week festivals exceeds the average post-holiday recovery multiplier.")
    elif int(row["prev_day_imputed_hours"]) > 0:
        tag = "Upstream D-1 Telemetry Gap & Level Jump"
        proven_parts.append(
            f"D-1 contained {int(row['prev_day_imputed_hours'])} missing/imputed hour(s) and depressed D-1 mean load ({row['causal_level_mw']:.1f} MW vs actual D={row['actual_mean_mw']:.1f} MW, {row['day_load_jump_mw']:+.1f} MW jump)."
        )
        hypotheses.append("Adjacent pre-gap operational curtailment or telemetry anomaly accompanied the missing-hour block on D-1.")
    elif abs(float(row["daily_temp_delta_c"])) >= 2.0:
        tag = "Unpredicted Weather Shock (Missing Forecast)"
        direction = "cooling" if row["daily_temp_delta_c"] < 0 else "warming"
        proven_parts.append(
            f"Realized day-D mean temperature shifted {row['daily_temp_delta_c']:+.2f}C vs D-1 ({row['prev_24h_temp_c']:.2f}C -> {row['actual_temp_mean_c']:.2f}C); day-D weather is excluded at forecast origin, leaving causal level {row['causal_level_mw']:.1f} MW misaligned ({row['day_load_jump_mw']:+.1f} MW load jump)."
        )
        hypotheses.append(f"Convective rain/cloud cover or sharp {direction} air-mass transition shifted cooling/AC utilization across all hours.")
    elif int(row["day_of_week"]) == 5 and abs(float(row["pred_minus_d7_mw"])) < 10.0 and abs(float(row["MBE (MW)"])) > 20.0:
        tag = "Same-Daytype Saturation Anchor"
        proven_parts.append(
            f"Saturday target predicted within {abs(row['pred_minus_d7_mw']):.1f} MW of prior Saturday D-7 ({row['naive_mae_mw']:.1f} MW naive MAE; model pred mean={row['pred_mean_mw']:.1f} MW) even though Friday D-1 sustained {row['causal_level_mw']:.1f} MW at {row['actual_temp_mean_c']:.1f}C."
        )
        hypotheses.append("Sustained multi-day heatwave weekend AC occupancy or Saturday industrial operation deviated from standard weekend discount.")
    else:
        tag = "Unmeasured Demand Regime Shift"
        proven_parts.append(
            f"Non-holiday day with small temperature delta ({row['daily_temp_delta_c']:+.2f}C vs D-1) yet actual load jumped {row['day_load_jump_mw']:+.1f} MW vs causal D-1 level ({row['causal_level_mw']:.1f} -> {row['actual_mean_mw']:.1f} MW)."
        )
        hypotheses.append("Unmeasured agricultural pumping schedules, industrial shift changes, or feeder load transfers unavailable in meteorological/calendar inputs.")

    return tag, " ".join(proven_parts), " ".join(hypotheses)


def compute_error_attribution_summary(obs: pd.DataFrame) -> pd.DataFrame:
    """Hierarchically attribute extreme hourly errors (|err| >= 30 MW and >= 40 MW) to disjoint buckets."""
    buckets = [
        ("Holiday / Day-After-Holiday", (obs["is_holiday"] == 1) | (obs["prev_day_is_holiday"] == 1)),
        ("Upstream D-1 Imputed Gap", obs["prev_day_imputed"]),
        ("Unpredicted Weather Shock (|ΔT| >= 1.5C)", obs["temp_prev_day_diff_c"].abs() >= 1.5),
        ("Large 24h Load Shift (>= P95) w/o Holiday or ΔT", obs["demand_24h_delta_mw"].abs() >= obs["demand_24h_delta_mw"].abs().quantile(0.95)),
        ("Extreme Evening Peak (>= P90 Load)", obs["actual_mw"] >= obs["actual_mw"].quantile(0.90)),
    ]

    rows: list[dict[str, Any]] = []
    for thresh in (30.0, 40.0):
        severe = obs.loc[obs["abs_error_mw"] >= thresh].copy()
        assigned = pd.Series(False, index=severe.index)
        total = len(severe)
        for label, cond in buckets:
            mask = cond.loc[severe.index] & (~assigned)
            cnt = int(mask.sum())
            assigned = assigned | mask
            rows.append(
                {
                    "threshold_mw": int(thresh),
                    "total_severe_hours": total,
                    "driver_bucket": label,
                    "count_hours": cnt,
                    "share_pct": round(cnt / total * 100.0, 2) if total > 0 else 0.0,
                }
            )
        rem = int((~assigned).sum())
        rows.append(
            {
                "threshold_mw": int(thresh),
                "total_severe_hours": total,
                "driver_bucket": "Unexplained Remaining Variance",
                "count_hours": rem,
                "share_pct": round(rem / total * 100.0, 2) if total > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_phase08_error_analysis(
    phase07_oof_path: Path | None = None,
    phase06_oof_path: Path | None = None,
    engineered_path: Path | None = None,
    clean_path: Path | None = None,
    best_model_path: Path | None = None,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 08 error analysis strictly on 2024 CV predictions."""
    from src.utils.visualization import generate_phase08_error_visualizations

    dirs = resolve_output_dirs(
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        figures_subdir="error_analysis",
    )
    out_reports = dirs["experiments"]
    err_fig_dir = dirs["figures"]

    obs, full_24 = build_error_analysis_frame(
        phase07_oof_path=phase07_oof_path,
        phase06_oof_path=phase06_oof_path,
        engineered_path=engineered_path,
        clean_path=clean_path,
    )
    cln_src = Path(clean_path) if clean_path is not None else CLEAN_DEMAND_PARQUET_PATH
    cln_pre = pd.read_parquet(cln_src).loc[:TRAIN_END]

    overall_metrics = compute_regression_metrics(obs["actual_mw"], obs["tuned_best_mw"])

    # 1. Horizon (1..24) & Hour of Day (0..23)
    horizon_df = _grouped_table(obs, "forecast_horizon_h", order=list(range(1, 25)))
    horizon_df["hour"] = horizon_df["forecast_horizon_h"] - 1

    # 2. Hour heatmaps (Hour x Weekday, Hour x Month)
    hm_hw_mae = obs.pivot_table(index="hour", columns="weekday_name", values="abs_error_mw", aggfunc="mean")[list(DAY_NAMES)].round(3)
    hm_hw_mbe = obs.pivot_table(index="hour", columns="weekday_name", values="error_mw", aggfunc="mean")[list(DAY_NAMES)].round(3)
    hm_hm_mae = obs.pivot_table(index="hour", columns="month", values="abs_error_mw", aggfunc="mean").round(3)
    hm_hm_mbe = obs.pivot_table(index="hour", columns="month", values="error_mw", aggfunc="mean").round(3)

    # 3. Weekday / Weekend & DOW
    weekday_df = _grouped_table(obs, "weekday_name", order=DAY_NAMES)
    daytype_df = _grouped_table(obs, "day_type", order=("Weekday", "Weekend"))

    # 4. Month & Season + YoY Growth Shift (2024 vs 2023)
    month_df = _grouped_table(obs, "month", order=list(range(1, 13)))
    y23_obs = cln_pre.loc["2023"]
    y23_obs = y23_obs.loc[~y23_obs["is_demand_imputed"]]
    y24_clean_obs = cln_pre.loc["2024"]
    y24_clean_obs = y24_clean_obs.loc[~y24_clean_obs["is_demand_imputed"]]
    m23_means = y23_obs.groupby(y23_obs.index.month)["demand_mw"].mean()
    m24_means = y24_clean_obs.groupby(y24_clean_obs.index.month)["demand_mw"].mean()
    month_df["mean_2023_mw"] = [round(float(m23_means.loc[m]), 2) for m in month_df["month"]]
    month_df["yoy_growth_pct"] = [
        round(float((m24_means.loc[m] - m23_means.loc[m]) / m23_means.loc[m] * 100.0), 2)
        for m in month_df["month"]
    ]
    season_df = _grouped_table(obs, "season_name", order=SEASON_ORDER)

    # 5. Peak, Low & Diurnal Regimes
    regime_df = _grouped_table(
        obs,
        "demand_regime",
        order=("Low (<=P10)", "Mid-Range (P10-P90)", "High Peak (P90-P95)", "Extreme Peak (>=P95)"),
    )
    diurnal_df = _grouped_table(
        obs,
        "diurnal_window",
        order=("Night Trough (01-05h)", "Morning Ramp (07-10h)", "Daytime Transition", "Evening Peak (18-22h)"),
    )

    # 6. Holidays & Transitions
    holiday_df = _grouped_table(
        obs,
        "holiday_status",
        order=("Regular Day", "Day-Before-Holiday", "Holiday", "Day-After-Holiday"),
    )
    per_holiday_df = _grouped_table(obs.loc[obs["is_holiday"] == 1], "date")
    per_day_after_holiday_df = _grouped_table(obs.loc[obs["prev_day_is_holiday"] == 1], "date")

    # 7. Sudden Spikes, Weather Shocks, Distribution Shift & Data Quality
    weather_shock_df = _grouped_table(
        obs,
        "temp_shock_bin",
        order=("<= -2.5C Cooling", "(-2.5, -1.0]C", "(-1.0, +1.0]C Calm", "(+1.0, +2.5]C", "> +2.5C Warming"),
    )
    p95_24h_jump = float(obs["demand_24h_delta_mw"].abs().quantile(0.95))
    p95_1h_ramp = float(obs["demand_1h_ramp_mw"].abs().quantile(0.95))

    special_slices = {
        "Large 24h Load Jump (>=P95)": obs.loc[obs["demand_24h_delta_mw"].abs() >= p95_24h_jump],
        "Normal 24h Load Change (<P95)": obs.loc[obs["demand_24h_delta_mw"].abs() < p95_24h_jump],
        "Large 1h Ramp (>=P95)": obs.loc[obs["demand_1h_ramp_mw"].abs() >= p95_1h_ramp],
        "Prev-Day Had Imputed Hours": obs.loc[obs["prev_day_imputed"]],
        "Prev-Day 100% Observed": obs.loc[~obs["prev_day_imputed"]],
        "Prev-Week Had Imputed Hours": obs.loc[obs["prev_week_imputed"]],
        "Phase01 IQR Outlier Hours (Low)": obs.loc[obs["is_demand_outlier_iqr"]],
        "Exceeds Prior Training Peak": obs.loc[obs["actual_mw"] > obs["load_hist_expanding_peak_mw"]],
    }
    special_conditions_df = pd.DataFrame(
        [{"condition": k, **_summarize_error_group(v)} for k, v in special_slices.items() if not v.empty]
    )

    fold_df = _grouped_table(obs, "period_label")

    # 8. Residual Distribution & Autocorrelation
    err_series = obs["error_mw"]
    abs_err_series = obs["abs_error_mw"]
    full_err_masked = full_24["error_mw"].where(full_24["is_observed"])
    residual_stats = {
        "n_observed_hours": int(len(obs)),
        "n_imputed_excluded_hours": int((~full_24["is_observed"]).sum()),
        "mean_bias_mw": round(float(err_series.mean()), 3),
        "median_bias_mw": round(float(err_series.median()), 3),
        "std_mw": round(float(err_series.std(ddof=1)), 3),
        "skewness": round(float(err_series.skew()), 3),
        "excess_kurtosis": round(float(err_series.kurtosis()), 3),
        "quantiles_error_mw": {
            f"p{int(q * 1000):03d}": round(float(v), 3)
            for q, v in err_series.quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).items()
        },
        "quantiles_abs_error_mw": {
            f"p{int(q * 100):02d}": round(float(v), 3)
            for q, v in abs_err_series.quantile([0.50, 0.75, 0.90, 0.95, 0.99, 1.00]).items()
        },
        "residual_autocorrelation": {
            f"lag_{lag}h": round(float(full_err_masked.autocorr(lag=lag)), 4)
            for lag in (1, 2, 3, 24, 48, 168)
        },
    }

    attribution_df = compute_error_attribution_summary(obs)

    # 9. Daily Errors & Worst-Performing Forecast Days (Top 12)
    daily_rows: list[dict[str, Any]] = []
    for d_str, grp in obs.groupby("date"):
        stats = _summarize_error_group(grp)
        worst_ts = grp["abs_error_mw"].idxmax()
        causal_lvl = float(grp["load_issue_roll24_mean_mw"].iloc[0])
        actual_temp = float(grp["temp_actual_c"].mean())
        prev_24h_temp = float(grp["temp_issue_roll24_mean_c"].iloc[0])
        daily_rec = {
            "date": d_str,
            "fold_id": int(grp["fold_id"].iloc[0]),
            "season": str(grp["season_name"].iloc[0]),
            "weekday": str(grp["weekday_name"].iloc[0]),
            "day_of_week": int(grp["day_of_week"].iloc[0]),
            "is_holiday": int(grp["is_holiday"].max()),
            "prev_day_is_holiday": int(grp["prev_day_is_holiday"].max()),
            "next_day_is_holiday": int(grp["next_day_is_holiday"].max()),
            "causal_level_mw": round(causal_lvl, 2),
            "day_load_jump_mw": round(stats["actual_mean_mw"] - causal_lvl, 2),
            "actual_temp_mean_c": round(actual_temp, 2),
            "prev_24h_temp_c": round(prev_24h_temp, 2),
            "daily_temp_delta_c": round(actual_temp - prev_24h_temp, 2),
            "prev_day_imputed_hours": int(grp["prev_day_imputed"].sum()),
            "worst_hour": int(worst_ts.hour),
            "worst_hour_actual_mw": round(float(grp.loc[worst_ts, "actual_mw"]), 2),
            "worst_hour_pred_mw": round(float(grp.loc[worst_ts, "tuned_best_mw"]), 2),
            "worst_hour_err_mw": round(float(grp.loc[worst_ts, "error_mw"]), 2),
            "worst_hour_pct_err": round(float(grp.loc[worst_ts, "pct_error_pct"]), 2),
            "naive_mae_mw": stats["Seasonal Naive MAE (MW)"],
            "pred_minus_d7_mw": round(stats["pred_mean_mw"] - float(grp["load_latest_same_daytype_mw"].mean()), 2),
            **stats,
        }
        daily_rows.append(daily_rec)

    daily_df = pd.DataFrame(daily_rows).sort_values("MAE (MW)", ascending=False).reset_index(drop=True)
    worst_days_df = daily_df.head(12).copy()
    tags, provens, hyps = [], [], []
    for _, row in worst_days_df.iterrows():
        t, p, h = _classify_worst_day_cause(row)
        tags.append(t)
        provens.append(p)
        hyps.append(h)
    worst_days_df["failure_category"] = tags
    worst_days_df["proven_evidence"] = provens
    worst_days_df["hypothesis"] = hyps

    # 10. Model Feature Importances vs Out-of-Fold Error Correlations
    model_src = Path(best_model_path) if best_model_path is not None else (MODELS_DIR / "phase07_best_tuned_model.joblib")
    fi_df = pd.DataFrame()
    if model_src.exists():
        bundle = joblib.load(model_src)
        est = bundle["estimator"]
        fcols = list(bundle["feature_cols"])
        if hasattr(est, "feature_importances_"):
            fi_rows = []
            for col, imp in zip(fcols, est.feature_importances_):
                s = obs[col]
                abs_corr = float(obs["abs_error_mw"].corr(s)) if s.std() > 0 else 0.0
                err_corr = float(obs["error_mw"].corr(s)) if s.std() > 0 else 0.0
                fi_rows.append(
                    {
                        "feature": col,
                        "model_importance": round(float(imp), 5),
                        "corr_with_abs_error": round(abs_corr, 4),
                        "corr_with_signed_error": round(err_corr, 4),
                    }
                )
            fi_df = pd.DataFrame(fi_rows).sort_values("model_importance", ascending=False).reset_index(drop=True)

    figure_paths: dict[str, str] = {}
    if write_outputs:
        out_reports.mkdir(parents=True, exist_ok=True)
        horizon_df.to_csv(out_reports / "phase08_error_by_horizon.csv", index=False)
        weekday_df.to_csv(out_reports / "phase08_error_by_weekday.csv", index=False)
        daytype_df.to_csv(out_reports / "phase08_error_by_daytype.csv", index=False)
        month_df.to_csv(out_reports / "phase08_error_by_month.csv", index=False)
        season_df.to_csv(out_reports / "phase08_error_by_season.csv", index=False)
        regime_df.to_csv(out_reports / "phase08_error_by_demand_regime.csv", index=False)
        diurnal_df.to_csv(out_reports / "phase08_error_by_diurnal_window.csv", index=False)
        holiday_df.to_csv(out_reports / "phase08_error_by_holiday_status.csv", index=False)
        per_holiday_df.to_csv(out_reports / "phase08_error_per_holiday_2024.csv", index=False)
        per_day_after_holiday_df.to_csv(out_reports / "phase08_error_per_day_after_holiday_2024.csv", index=False)
        weather_shock_df.to_csv(out_reports / "phase08_error_by_weather_shock.csv", index=False)
        special_conditions_df.to_csv(out_reports / "phase08_error_special_conditions.csv", index=False)
        fold_df.to_csv(out_reports / "phase08_error_by_fold.csv", index=False)
        attribution_df.to_csv(out_reports / "phase08_extreme_error_attribution.csv", index=False)
        daily_df.to_csv(out_reports / "phase08_daily_errors_2024.csv", index=False)
        worst_days_df.to_csv(out_reports / "phase08_worst_days_case_studies.csv", index=False)
        hm_hw_mae.to_csv(out_reports / "phase08_heatmap_hour_weekday_mae.csv")
        hm_hm_mae.to_csv(out_reports / "phase08_heatmap_hour_month_mae.csv")
        if not fi_df.empty:
            fi_df.to_csv(out_reports / "phase08_feature_importance_vs_error_corr.csv", index=False)

        figure_paths = generate_phase08_error_visualizations(
            obs_df=obs,
            full_24_df=full_24,
            daily_df=daily_df,
            worst_days_df=worst_days_df,
            horizon_df=horizon_df,
            hm_hw_mae=hm_hw_mae,
            hm_hm_mae=hm_hm_mae,
            weekday_df=weekday_df,
            holiday_df=holiday_df,
            per_holiday_df=per_holiday_df,
            month_df=month_df,
            regime_df=regime_df,
            weather_shock_df=weather_shock_df,
            attribution_df=attribution_df,
            figures_dir=err_fig_dir,
        )

        summary = {
            "evaluation_scope": "2024 DayAheadExpandingCV Out-of-Fold (Tuned Exact GBR Trial #24 vs References)",
            "holdout_2025_untouched": True,
            "data_window": {
                "start": str(full_24.index.min()),
                "end": str(full_24.index.max()),
                "total_hours": int(len(full_24)),
                "observed_hours": int(len(obs)),
                "imputed_hours_excluded_from_metrics": int((~full_24["is_observed"]).sum()),
            },
            "overall_metrics_tuned_best": overall_metrics,
            "residual_diagnostics": residual_stats,
            "thresholds": {
                "demand_p10_mw": round(float(obs["actual_mw"].quantile(0.10)), 2),
                "demand_p90_mw": round(float(obs["actual_mw"].quantile(0.90)), 2),
                "demand_p95_mw": round(float(obs["actual_mw"].quantile(0.95)), 2),
                "jump_24h_p95_mw": round(p95_24h_jump, 2),
                "ramp_1h_p95_mw": round(p95_1h_ramp, 2),
            },
            "top_4_model_feature_importance_sum": round(float(fi_df.head(4)["model_importance"].sum()), 4) if not fi_df.empty else None,
            "worst_day": worst_days_df.iloc[0][["date", "MAE (MW)", "MBE (MW)", "WAPE (%)", "Max AbsErr (MW)", "failure_category"]].to_dict(),
            "error_visualization_directory": str(err_fig_dir),
            "figure_paths": figure_paths,
        }
        (out_reports / "phase08_error_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "obs_df": obs,
        "full_24_df": full_24,
        "overall_metrics": overall_metrics,
        "residual_stats": residual_stats,
        "horizon_df": horizon_df,
        "weekday_df": weekday_df,
        "daytype_df": daytype_df,
        "month_df": month_df,
        "season_df": season_df,
        "regime_df": regime_df,
        "diurnal_df": diurnal_df,
        "holiday_df": holiday_df,
        "per_holiday_df": per_holiday_df,
        "per_day_after_holiday_df": per_day_after_holiday_df,
        "weather_shock_df": weather_shock_df,
        "special_conditions_df": special_conditions_df,
        "fold_df": fold_df,
        "attribution_df": attribution_df,
        "daily_df": daily_df,
        "worst_days_df": worst_days_df,
        "feature_importance_df": fi_df,
        "figure_paths": figure_paths,
        "holdout_2025_untouched": True,
    }
