"""Exploratory Data Analysis computations for validated hourly electricity demand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, pacf

from src.config import (
    CLEAN_DEMAND_PARQUET_PATH,
    SEASON_MAP,
    SEASON_ORDER,
    TARGET_COL,
    resolve_output_dirs,
)

DAY_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def load_validated_demand(path: Path | None = None) -> pd.DataFrame:
    """Load the Phase 01 validated hourly demand dataset with derived calendar helpers."""
    source = Path(path) if path is not None else CLEAN_DEMAND_PARQUET_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Cleaned demand parquet not found at {source}. Run Phase 01 validation first."
        )
    df = pd.read_parquet(source)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Loaded cleaned dataset does not have a DatetimeIndex.")
    if df.index.tz is None:
        raise ValueError("Loaded cleaned dataset must have a timezone-aware DatetimeIndex.")
    out = df.copy()
    out["year"] = out.index.year
    out["month"] = out.index.month
    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.day_of_week
    out["day_name"] = out.index.day_name()
    out["is_weekend"] = out["dayofweek"] >= 5
    out["season"] = pd.Categorical(
        out["month"].map(SEASON_MAP), categories=list(SEASON_ORDER), ordered=True
    )
    return out


def _observed_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Return non-imputed rows so distributional summaries exclude imputed placeholders."""
    if "is_demand_imputed" in df.columns:
        return df.loc[~df["is_demand_imputed"]].copy()
    return df.copy()


def compute_overall_distribution_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overall descriptive statistics, load factor, and shape metrics."""
    obs = _observed_slice(df)[TARGET_COL]
    mean_val = float(obs.mean())
    max_val = float(obs.max())
    min_val = float(obs.min())
    q25, q50, q75 = [float(v) for v in obs.quantile([0.25, 0.50, 0.75])]
    return {
        "total_grid_hours": int(len(df)),
        "observed_hours": int(len(obs)),
        "imputed_hours": int(len(df) - len(obs)),
        "mean_mw": round(mean_val, 2),
        "std_mw": round(float(obs.std()), 2),
        "min_mw": round(min_val, 2),
        "q05_mw": round(float(obs.quantile(0.05)), 2),
        "q25_mw": round(q25, 2),
        "median_mw": round(q50, 2),
        "q75_mw": round(q75, 2),
        "q95_mw": round(float(obs.quantile(0.95)), 2),
        "q99_mw": round(float(obs.quantile(0.99)), 2),
        "max_mw": round(max_val, 2),
        "iqr_mw": round(q75 - q25, 2),
        "skewness": round(float(obs.skew()), 3),
        "excess_kurtosis": round(float(obs.kurtosis()), 3),
        "overall_load_factor": round(mean_val / max_val, 4),
        "peak_to_min_ratio": round(max_val / min_val, 3),
    }


def compute_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize demand across hours 0..23 overall and by weekday vs. weekend."""
    obs = _observed_slice(df)
    grp = obs.groupby("hour")[TARGET_COL]
    prof = pd.DataFrame(
        {
            "count": grp.count(),
            "mean_mw": grp.mean(),
            "std_mw": grp.std(),
            "min_mw": grp.min(),
            "p10_mw": grp.quantile(0.10),
            "q25_mw": grp.quantile(0.25),
            "median_mw": grp.median(),
            "q75_mw": grp.quantile(0.75),
            "p90_mw": grp.quantile(0.90),
            "p95_mw": grp.quantile(0.95),
            "max_mw": grp.max(),
        }
    )
    non_hol = obs[obs["is_holiday"] == 0]
    prof["weekday_mean_mw"] = (
        non_hol[~non_hol["is_weekend"]].groupby("hour")[TARGET_COL].mean()
    )
    prof["saturday_mean_mw"] = (
        non_hol[non_hol["dayofweek"] == 5].groupby("hour")[TARGET_COL].mean()
    )
    prof["sunday_mean_mw"] = (
        non_hol[non_hol["dayofweek"] == 6].groupby("hour")[TARGET_COL].mean()
    )
    prof["holiday_mean_mw"] = obs[obs["is_holiday"] == 1].groupby("hour")[TARGET_COL].mean()
    return prof.round(2)


def compute_daily_and_trend_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute daily summary series and long-term trend/growth metrics."""
    daily_mean = df[TARGET_COL].resample("D").mean()
    daily = pd.DataFrame(index=daily_mean.index)
    daily["mean_mw"] = daily_mean
    daily["max_mw"] = df[TARGET_COL].resample("D").max()
    daily["min_mw"] = df[TARGET_COL].resample("D").min()
    daily["load_factor"] = daily["mean_mw"] / daily["max_mw"]
    daily["temp_mean_c"] = df["temperature_c"].resample("D").mean()
    daily["is_holiday"] = df["is_holiday"].resample("D").max()
    daily["rolling_30d_mean_mw"] = daily["mean_mw"].rolling(30, center=True).mean()
    daily["rolling_365d_mean_mw"] = daily["mean_mw"].rolling(365, center=True).mean()

    obs = _observed_slice(df)
    yearly_tbl = (
        obs.groupby("year")[TARGET_COL]
        .agg(count="count", mean_mw="mean", std_mw="std", min_mw="min", max_mw="max")
        .round(2)
    )
    yearly_dict = yearly_tbl.to_dict(orient="index")

    y23 = float(yearly_tbl.loc[2023, "mean_mw"])
    y24 = float(yearly_tbl.loc[2024, "mean_mw"])
    y25 = float(yearly_tbl.loc[2025, "mean_mw"])

    trend_stats = {
        "yearly_observed_stats": {str(k): v for k, v in yearly_dict.items()},
        "yoy_mean_growth_2023_to_2024_pct": round((y24 / y23 - 1.0) * 100.0, 2),
        "yoy_mean_growth_2024_to_2025_pct": round((y25 / y24 - 1.0) * 100.0, 2),
        "overall_mean_growth_2023_to_2025_pct": round((y25 / y23 - 1.0) * 100.0, 2),
        "daily_mean_min_mw": round(float(daily["mean_mw"].min()), 2),
        "daily_mean_max_mw": round(float(daily["mean_mw"].max()), 2),
        "daily_load_factor_mean": round(float(daily["load_factor"].mean()), 4),
        "daily_load_factor_min": round(float(daily["load_factor"].min()), 4),
        "daily_load_factor_max": round(float(daily["load_factor"].max()), 4),
        "daily_day_over_day_abs_change_mean_mw": round(
            float(daily["mean_mw"].diff().abs().mean()), 2
        ),
    }
    return daily, trend_stats


def compute_weekly_profile(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare Monday-Sunday and Weekday vs. Weekend demand patterns."""
    obs = _observed_slice(df)
    grp = obs.groupby("dayofweek")[TARGET_COL]
    dow_df = pd.DataFrame(
        {
            "day_name": list(DAY_NAMES),
            "count": grp.count().to_numpy(),
            "mean_mw": grp.mean().to_numpy(),
            "std_mw": grp.std().to_numpy(),
            "q25_mw": grp.quantile(0.25).to_numpy(),
            "median_mw": grp.median().to_numpy(),
            "q75_mw": grp.quantile(0.75).to_numpy(),
            "min_mw": grp.min().to_numpy(),
            "max_mw": grp.max().to_numpy(),
        },
        index=pd.Index(range(7), name="dayofweek"),
    ).round(2)

    non_hol = obs[obs["is_holiday"] == 0]
    wd = non_hol[~non_hol["is_weekend"]][TARGET_COL]
    sat = non_hol[non_hol["dayofweek"] == 5][TARGET_COL]
    sun = non_hol[non_hol["dayofweek"] == 6][TARGET_COL]
    we = non_hol[non_hol["is_weekend"]][TARGET_COL]

    wk_summary = {
        "weekday_non_holiday_mean_mw": round(float(wd.mean()), 2),
        "weekend_non_holiday_mean_mw": round(float(we.mean()), 2),
        "saturday_non_holiday_mean_mw": round(float(sat.mean()), 2),
        "sunday_non_holiday_mean_mw": round(float(sun.mean()), 2),
        "saturday_vs_weekday_pct": round((float(sat.mean()) / float(wd.mean()) - 1.0) * 100.0, 2),
        "sunday_vs_weekday_pct": round((float(sun.mean()) / float(wd.mean()) - 1.0) * 100.0, 2),
        "weekend_vs_weekday_pct": round((float(we.mean()) / float(wd.mean()) - 1.0) * 100.0, 2),
    }
    return dow_df, wk_summary


def compute_monthly_and_seasonal_profiles(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute monthly, monthly-by-year, seasonal, and seasonal-hourly demand tables."""
    obs = _observed_slice(df)
    monthly = (
        obs.groupby("month")
        .agg(
            count=(TARGET_COL, "count"),
            mean_mw=(TARGET_COL, "mean"),
            std_mw=(TARGET_COL, "std"),
            min_mw=(TARGET_COL, "min"),
            median_mw=(TARGET_COL, "median"),
            max_mw=(TARGET_COL, "max"),
            mean_temp_c=("temperature_c", "mean"),
            mean_humidity_pct=("humidity_pct", "mean"),
        )
        .round(2)
    )

    monthly_by_year = obs.pivot_table(
        index="month", columns="year", values=TARGET_COL, aggfunc="mean"
    ).round(2)

    seasonal = (
        obs.groupby("season", observed=False)
        .agg(
            count=(TARGET_COL, "count"),
            mean_mw=(TARGET_COL, "mean"),
            std_mw=(TARGET_COL, "std"),
            min_mw=(TARGET_COL, "min"),
            median_mw=(TARGET_COL, "median"),
            q95_mw=(TARGET_COL, lambda s: s.quantile(0.95)),
            max_mw=(TARGET_COL, "max"),
            mean_temp_c=("temperature_c", "mean"),
            mean_humidity_pct=("humidity_pct", "mean"),
        )
        .round(2)
    )

    seasonal_hourly = (
        obs.groupby(["hour", "season"], observed=False)[TARGET_COL].mean().unstack("season").round(2)
    )
    return monthly, monthly_by_year, seasonal, seasonal_hourly


def compute_peak_and_minimum_analysis(df: pd.DataFrame, top_k: int = 10) -> dict[str, Any]:
    """Analyze extreme peak and minimum load periods plus load duration quantiles."""
    obs = _observed_slice(df)
    cols = [TARGET_COL, "temperature_c", "humidity_pct", "is_holiday", "day_name", "season"]

    top_peaks = obs.nlargest(top_k, TARGET_COL)[cols].copy()
    top_peaks.index = top_peaks.index.strftime("%Y-%m-%d %H:%M")

    lowest_hours = obs.nsmallest(top_k, TARGET_COL)[cols].copy()
    lowest_hours.index = lowest_hours.index.strftime("%Y-%m-%d %H:%M")

    p95_thresh = float(obs[TARGET_COL].quantile(0.95))
    peak_slice = obs[obs[TARGET_COL] >= p95_thresh]
    top5_by_hour = peak_slice["hour"].value_counts().sort_index().to_dict()
    top5_by_month = peak_slice["month"].value_counts().sort_index().to_dict()
    top5_by_season = {str(k): int(v) for k, v in peak_slice["season"].value_counts().items()}

    p05_thresh = float(obs[TARGET_COL].quantile(0.05))
    low_slice = obs[obs[TARGET_COL] <= p05_thresh]
    bottom5_by_hour = low_slice["hour"].value_counts().sort_index().to_dict()
    bottom5_by_month = low_slice["month"].value_counts().sort_index().to_dict()

    ldc_probs = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    ldc_values = {
        f"exceeded_{int((1.0 - p) * 100)}pct": round(float(obs[TARGET_COL].quantile(p)), 2)
        for p in ldc_probs
    }

    return {
        "p95_peak_threshold_mw": round(p95_thresh, 2),
        "p05_low_threshold_mw": round(p05_thresh, 2),
        "top_peaks": top_peaks.reset_index().rename(columns={"index": "timestamp"}).to_dict(orient="records"),
        "lowest_hours": lowest_hours.reset_index().rename(columns={"index": "timestamp"}).to_dict(orient="records"),
        "top5pct_hours_by_hour_of_day": {str(k): int(v) for k, v in top5_by_hour.items()},
        "top5pct_hours_by_month": {str(k): int(v) for k, v in top5_by_month.items()},
        "top5pct_hours_by_season": top5_by_season,
        "bottom5pct_hours_by_hour_of_day": {str(k): int(v) for k, v in bottom5_by_hour.items()},
        "bottom5pct_hours_by_month": {str(k): int(v) for k, v in bottom5_by_month.items()},
        "load_duration_quantiles_mw": ldc_values,
    }


def compute_mstl_decomposition(df: pd.DataFrame) -> dict[str, Any]:
    """Run MSTL (24h and 168h seasonal periods) on continuous cleaned demand."""
    series = df[TARGET_COL].copy()
    mstl = MSTL(series, periods=(24, 168), stl_kwargs={"robust": True}).fit()

    total_var = float(np.var(series.to_numpy()))
    trend_var = float(np.var(mstl.trend.to_numpy()))
    s24_var = float(np.var(mstl.seasonal["seasonal_24"].to_numpy()))
    s168_var = float(np.var(mstl.seasonal["seasonal_168"].to_numpy()))
    resid_var = float(np.var(mstl.resid.to_numpy()))

    components = pd.DataFrame(
        {
            "observed": series,
            "trend": mstl.trend,
            "seasonal_24": mstl.seasonal["seasonal_24"],
            "seasonal_168": mstl.seasonal["seasonal_168"],
            "resid": mstl.resid,
        },
        index=series.index,
    )

    return {
        "components_df": components,
        "summary": {
            "periods": [24, 168],
            "total_std_mw": round(float(series.std()), 2),
            "trend_std_mw": round(float(mstl.trend.std()), 2),
            "seasonal_24_std_mw": round(float(mstl.seasonal["seasonal_24"].std()), 2),
            "seasonal_168_std_mw": round(float(mstl.seasonal["seasonal_168"].std()), 2),
            "resid_std_mw": round(float(mstl.resid.std()), 2),
            "variance_share_pct": {
                "trend": round(trend_var / total_var * 100.0, 2),
                "seasonal_24": round(s24_var / total_var * 100.0, 2),
                "seasonal_168": round(s168_var / total_var * 100.0, 2),
                "resid": round(resid_var / total_var * 100.0, 2),
            },
        },
    }


def compute_autocorrelation(df: pd.DataFrame, nlags: int = 192) -> dict[str, Any]:
    """Compute ACF and PACF up to ``nlags`` hours on the continuous demand series."""
    series = df[TARGET_COL].to_numpy(dtype="float64")
    acf_vals = acf(series, nlags=nlags, fft=True)
    pacf_vals = pacf(series, nlags=nlags, method="ywm")

    key_lags = [1, 2, 3, 12, 24, 48, 72, 96, 120, 144, 168, 192]
    key_lags = [lag for lag in key_lags if lag <= nlags]

    return {
        "nlags": nlags,
        "acf": acf_vals,
        "pacf": pacf_vals,
        "conf_bound_95": round(float(1.96 / np.sqrt(len(series))), 4),
        "key_lags_acf": {str(lag): round(float(acf_vals[lag]), 4) for lag in key_lags},
        "key_lags_pacf": {str(lag): round(float(pacf_vals[lag]), 4) for lag in key_lags},
    }


def compute_exogenous_relationships(df: pd.DataFrame) -> dict[str, Any]:
    """Explore empirical associations (not causal claims) with weather and holidays."""
    obs = _observed_slice(df)

    # Temperature bins
    bins = [-10, 12, 18, 26, 32, 38, 55]
    labels = ["<12C", "12-18C", "18-26C", "26-32C", "32-38C", ">=38C"]
    obs["temp_bin"] = pd.cut(obs["temperature_c"], bins=bins, labels=labels, right=False)
    temp_bins = (
        obs.groupby("temp_bin", observed=False)[TARGET_COL]
        .agg(count="count", mean_mw="mean", std_mw="std", median_mw="median", max_mw="max")
        .round(2)
    )

    # Seasonal correlation with temperature and humidity (empirical co-variation)
    seasonal_corr: dict[str, dict[str, float]] = {}
    for season in SEASON_ORDER:
        sub = obs[obs["season"] == season]
        seasonal_corr[season] = {
            "pearson_temp": round(float(sub[TARGET_COL].corr(sub["temperature_c"], method="pearson")), 4),
            "spearman_temp": round(float(sub[TARGET_COL].corr(sub["temperature_c"], method="spearman")), 4),
            "pearson_humidity": round(float(sub[TARGET_COL].corr(sub["humidity_pct"], method="pearson")), 4),
        }

    hot = obs[obs["temperature_c"] >= 30.0]
    hum_hot_bins = pd.cut(hot["humidity_pct"], bins=[0, 35, 55, 101], labels=["Dry (<35%)", "Moderate (35-55%)", "Humid (>=55%)"])
    humidity_when_hot = (
        hot.groupby(hum_hot_bins, observed=False)[TARGET_COL]
        .agg(count="count", mean_mw="mean", max_mw="max")
        .round(2)
    )

    # Holiday and day-after-holiday comparison
    daily_hol = df["is_holiday"].resample("D").max()
    after_hol_dates = set(daily_hol[daily_hol.shift(1).fillna(0) == 1].index.date)
    obs_dates = pd.Series(obs.index.date, index=obs.index)
    is_after_hol = obs_dates.isin(after_hol_dates) & (obs["is_holiday"] == 0)

    hol_vals = obs[obs["is_holiday"] == 1][TARGET_COL]
    non_hol_wd_vals = obs[(obs["is_holiday"] == 0) & (~obs["is_weekend"])][TARGET_COL]
    after_hol_vals = obs[is_after_hol][TARGET_COL]

    return {
        "overall_pearson_temp": round(float(obs[TARGET_COL].corr(obs["temperature_c"])), 4),
        "overall_spearman_temp": round(float(obs[TARGET_COL].corr(obs["temperature_c"], method="spearman")), 4),
        "overall_pearson_humidity": round(float(obs[TARGET_COL].corr(obs["humidity_pct"])), 4),
        "temperature_bins": temp_bins.reset_index().to_dict(orient="records"),
        "seasonal_correlations": seasonal_corr,
        "humidity_when_temp_ge_30c": humidity_when_hot.reset_index().to_dict(orient="records"),
        "holiday_comparison": {
            "holiday_hours": int(len(hol_vals)),
            "holiday_mean_mw": round(float(hol_vals.mean()), 2),
            "non_holiday_weekday_mean_mw": round(float(non_hol_wd_vals.mean()), 2),
            "holiday_vs_weekday_pct": round(
                (float(hol_vals.mean()) / float(non_hol_wd_vals.mean()) - 1.0) * 100.0, 2
            ),
            "day_after_holiday_hours": int(len(after_hol_vals)),
            "day_after_holiday_mean_mw": round(float(after_hol_vals.mean()), 2),
        },
    }


def analyze_outliers_and_missing_intervals(df: pd.DataFrame) -> dict[str, Any]:
    """Characterize flagged extreme observations and temporal spread of missing intervals."""
    obs = _observed_slice(df)
    iqr_rows = obs[obs["is_demand_outlier_iqr"]]
    hz_rows = obs[obs["is_demand_outlier_hourly_z"]]

    iqr_high = iqr_rows[iqr_rows[TARGET_COL] > obs[TARGET_COL].median()]
    iqr_low = iqr_rows[iqr_rows[TARGET_COL] < obs[TARGET_COL].median()]

    imputed = df[df["is_demand_imputed"]]
    missing_by_year = {str(k): int(v) for k, v in imputed["year"].value_counts().sort_index().items()}
    missing_by_month = {str(k): int(v) for k, v in imputed["month"].value_counts().sort_index().items()}
    missing_by_hour = {str(k): int(v) for k, v in imputed["hour"].value_counts().sort_index().items()}

    hz_preview = hz_rows[[TARGET_COL, "temperature_c", "humidity_pct", "is_holiday", "season"]].copy()
    hz_preview.index = hz_preview.index.strftime("%Y-%m-%d %H:%M")

    return {
        "iqr_flagged_total": int(len(iqr_rows)),
        "iqr_high_tail_count": int(len(iqr_high)),
        "iqr_high_tail_seasons": {str(k): int(v) for k, v in iqr_high["season"].value_counts().items()},
        "iqr_low_tail_count": int(len(iqr_low)),
        "iqr_low_tail_holiday_count": int((iqr_low["is_holiday"] == 1).sum()),
        "hourly_mod_z_flagged_total": int(len(hz_rows)),
        "hourly_mod_z_records": hz_preview.reset_index().rename(columns={"index": "timestamp"}).to_dict(orient="records"),
        "missing_hours_total": int(len(imputed)),
        "missing_by_year": missing_by_year,
        "missing_by_month": missing_by_month,
        "missing_by_hour": missing_by_hour,
    }


def run_phase02_eda(
    clean_path: Path | None = None,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute full Phase 02 EDA pipeline and optionally persist figures and JSON summaries."""
    from src.utils.visualization import generate_phase02_figures

    df = load_validated_demand(path=clean_path)

    overall_stats = compute_overall_distribution_stats(df)
    hourly_prof = compute_hourly_profile(df)
    daily_df, trend_stats = compute_daily_and_trend_stats(df)
    weekly_prof, weekly_summary = compute_weekly_profile(df)
    monthly_prof, monthly_by_year, seasonal_prof, seasonal_hourly = compute_monthly_and_seasonal_profiles(df)
    peak_min = compute_peak_and_minimum_analysis(df, top_k=10)
    mstl_res = compute_mstl_decomposition(df)
    acf_res = compute_autocorrelation(df, nlags=192)
    exog_res = compute_exogenous_relationships(df)
    outliers_missing = analyze_outliers_and_missing_intervals(df)

    eda_summary: dict[str, Any] = {
        "overall_distribution": overall_stats,
        "trend_and_growth": trend_stats,
        "weekly_summary": weekly_summary,
        "weekly_profile": weekly_prof.to_dict(orient="index"),
        "monthly_profile": monthly_prof.to_dict(orient="index"),
        "monthly_by_year_mean_mw": monthly_by_year.to_dict(),
        "seasonal_profile": {str(k): v for k, v in seasonal_prof.to_dict(orient="index").items()},
        "hourly_profile": hourly_prof.to_dict(orient="index"),
        "peak_and_minimum": peak_min,
        "mstl_decomposition": mstl_res["summary"],
        "autocorrelation": {
            "nlags": acf_res["nlags"],
            "conf_bound_95": acf_res["conf_bound_95"],
            "key_lags_acf": acf_res["key_lags_acf"],
            "key_lags_pacf": acf_res["key_lags_pacf"],
        },
        "exogenous_relationships": exog_res,
        "outliers_and_missing": outliers_missing,
    }

    figure_paths: dict[str, str] = {}
    if write_outputs:
        dirs = resolve_output_dirs(reports_dir=reports_dir, figures_dir=figures_dir)
        fig_dir = dirs["figures"]
        rep_dir = dirs["experiments"]
        rep_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)

        figure_paths = generate_phase02_figures(
            df=df,
            daily_df=daily_df,
            hourly_prof=hourly_prof,
            weekly_prof=weekly_prof,
            monthly_by_year=monthly_by_year,
            seasonal_hourly=seasonal_hourly,
            mstl_components=mstl_res["components_df"],
            mstl_summary=mstl_res["summary"],
            acf_res=acf_res,
            peak_min=peak_min,
            figures_dir=fig_dir,
        )

        summary_path = rep_dir / "phase02_eda_summary.json"
        summary_path.write_text(json.dumps(eda_summary, indent=2, default=str) + "\n", encoding="utf-8")

    return {
        "df": df,
        "daily_df": daily_df,
        "hourly_profile": hourly_prof,
        "weekly_profile": weekly_prof,
        "monthly_profile": monthly_prof,
        "monthly_by_year": monthly_by_year,
        "seasonal_profile": seasonal_prof,
        "seasonal_hourly": seasonal_hourly,
        "mstl_components": mstl_res["components_df"],
        "acf_res": acf_res,
        "eda_summary": eda_summary,
        "figure_paths": figure_paths,
    }
