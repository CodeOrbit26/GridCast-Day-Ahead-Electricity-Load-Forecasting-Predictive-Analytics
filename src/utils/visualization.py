"""Reproducible Matplotlib visualizations for Exploratory Data Analysis (Phase 02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import REPORT_FIGURES_DIR, SEASON_ORDER, TARGET_COL, TEST_START


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_complete_timeseries(
    df: pd.DataFrame, daily_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot full 3-year hourly demand with 30-day and 365-day rolling trends."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 4.8))
    ax.plot(df.index, df[TARGET_COL], color="#64748b", lw=0.35, alpha=0.45, label="Hourly demand (MW)")
    ax.plot(
        daily_df.index,
        daily_df["rolling_30d_mean_mw"],
        color="#2563eb",
        lw=1.8,
        label="30-day centered mean",
    )
    ax.plot(
        daily_df.index,
        daily_df["rolling_365d_mean_mw"],
        color="#dc2626",
        lw=2.2,
        label="365-day centered trend",
    )
    split_ts = pd.Timestamp(TEST_START, tz=df.index.tz)
    ax.axvline(split_ts, color="#111827", ls="--", lw=1.4, label="Chronological split (2025-01-01)")
    ax.set_title("Regional Electricity Demand (2023–2025): Seasonal Cycles and Upward Growth Trend")
    ax.set_ylabel("Demand (MW)")
    ax.set_xlabel("Timestamp (Asia/Kolkata)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left", ncol=4, frameon=True)
    return _save_fig(fig, out_path)


def plot_demand_distribution(df: pd.DataFrame, out_path: Path) -> str:
    """Plot overall demand histogram/KDE and yearly shift across 2023-2025."""
    _apply_style()
    obs = df.loc[~df["is_demand_imputed"]] if "is_demand_imputed" in df.columns else df
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

    vals = obs[TARGET_COL]
    axes[0].hist(vals, bins=55, density=True, color="#3b82f6", alpha=0.55, edgecolor="white")
    vals.plot(kind="kde", ax=axes[0], color="#1e3a8a", lw=2, label="KDE")
    for label, x, col, ls in [
        ("Median", float(vals.median()), "#059669", "-"),
        ("Mean", float(vals.mean()), "#dc2626", "--"),
        ("P95", float(vals.quantile(0.95)), "#d97706", ":"),
    ]:
        axes[0].axvline(x, color=col, ls=ls, lw=1.6, label=f"{label}: {x:.1f} MW")
    axes[0].set_title("Overall Hourly Demand Distribution (Observed N = 26,252)")
    axes[0].set_xlabel("Demand (MW)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True)

    colors = {2023: "#2563eb", 2024: "#16a34a", 2025: "#dc2626"}
    for yr in sorted(obs["year"].unique()):
        sub = obs.loc[obs["year"] == yr, TARGET_COL]
        sub.plot(kind="kde", ax=axes[1], lw=2.0, color=colors.get(yr, "black"), label=f"{yr} (mean {sub.mean():.1f} MW)")
    axes[1].set_title("Annual Demand Density Shift (2023 → 2025)")
    axes[1].set_xlabel("Demand (MW)")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_hourly_and_seasonal_profiles(
    hourly_prof: pd.DataFrame, seasonal_hourly: pd.DataFrame, out_path: Path
) -> str:
    """Plot 24-hour distribution bands, day-type overlays, and seasonal diurnal curves."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    hrs = hourly_prof.index

    axes[0].fill_between(
        hrs, hourly_prof["p10_mw"], hourly_prof["p90_mw"], color="#93c5fd", alpha=0.30, label="10th–90th pct"
    )
    axes[0].fill_between(
        hrs, hourly_prof["q25_mw"], hourly_prof["q75_mw"], color="#3b82f6", alpha=0.30, label="25th–75th pct (IQR)"
    )
    axes[0].plot(hrs, hourly_prof["weekday_mean_mw"], color="#111827", lw=2.1, marker="o", ms=3.5, label="Weekday mean")
    axes[0].plot(hrs, hourly_prof["sunday_mean_mw"], color="#d97706", lw=1.8, ls="--", label="Sunday mean")
    axes[0].plot(hrs, hourly_prof["holiday_mean_mw"], color="#dc2626", lw=1.8, ls="-.", label="Holiday mean")
    axes[0].set_title("24-Hour Load Profile by Day Type")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Demand (MW)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    season_colors = {
        "Winter": "#2563eb",
        "Summer": "#dc2626",
        "Monsoon": "#059669",
        "Post-monsoon": "#d97706",
    }
    for season in SEASON_ORDER:
        if season in seasonal_hourly.columns:
            axes[1].plot(
                seasonal_hourly.index,
                seasonal_hourly[season],
                lw=2.1,
                marker="o",
                ms=3.5,
                color=season_colors[season],
                label=season,
            )
    axes[1].set_title("Average 24-Hour Demand Profile by Season")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Mean Demand (MW)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_boxplots_hour_and_weekday(df: pd.DataFrame, out_path: Path) -> str:
    """Create box plots of observed demand across hours 0..23 and weekdays Mon..Sun."""
    _apply_style()
    obs = df.loc[~df["is_demand_imputed"]] if "is_demand_imputed" in df.columns else df
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.2))

    hourly_groups = [obs.loc[obs["hour"] == h, TARGET_COL].to_numpy() for h in range(24)]
    axes[0].boxplot(
        hourly_groups,
        tick_labels=[str(h) for h in range(24)],
        patch_artist=True,
        boxprops=dict(facecolor="#bfdbfe", color="#1d4ed8"),
        medianprops=dict(color="#dc2626", lw=1.6),
        flierprops=dict(marker=".", markersize=2.5, alpha=0.35, markeredgecolor="#475569"),
    )
    axes[0].set_title("Hourly Demand Distribution (Box Plots by Hour of Day)")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Demand (MW)")

    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_groups = [obs.loc[obs["dayofweek"] == d, TARGET_COL].to_numpy() for d in range(7)]
    axes[1].boxplot(
        dow_groups,
        tick_labels=day_labels,
        patch_artist=True,
        boxprops=dict(facecolor="#fde68a", color="#b45309"),
        medianprops=dict(color="#dc2626", lw=1.6),
        flierprops=dict(marker=".", markersize=2.5, alpha=0.35, markeredgecolor="#475569"),
    )
    axes[1].set_title("Weekly Demand Distribution (Box Plots by Day of Week)")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Demand (MW)")

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_weekday_and_monthly_profiles(
    weekly_prof: pd.DataFrame, monthly_by_year: pd.DataFrame, out_path: Path
) -> str:
    """Plot day-of-week profile and monthly mean demand across 2023-2025."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

    x_pos = np.arange(len(weekly_prof))
    bar_colors = ["#3b82f6"] * 5 + ["#f59e0b", "#ef4444"]
    axes[0].bar(
        x_pos,
        weekly_prof["mean_mw"],
        yerr=weekly_prof["std_mw"],
        capsize=4,
        color=bar_colors,
        alpha=0.85,
        edgecolor="#1e293b",
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([d[:3] for d in weekly_prof["day_name"]])
    axes[0].set_title("Day-of-Week Mean Demand (±1 SD)")
    axes[0].set_ylabel("Demand (MW)")
    axes[0].set_ylim(0, max(weekly_prof["mean_mw"] + weekly_prof["std_mw"]) * 1.12)
    for i, m in enumerate(weekly_prof["mean_mw"]):
        axes[0].text(
            i,
            m * 0.45,
            f"{m:.1f}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5),
        )

    year_colors = {2023: "#2563eb", 2024: "#16a34a", 2025: "#dc2626"}
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for yr in sorted(monthly_by_year.columns):
        axes[1].plot(
            monthly_by_year.index,
            monthly_by_year[yr],
            marker="o",
            lw=2.0,
            color=year_colors.get(yr, "black"),
            label=str(yr),
        )
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xticklabels(month_labels)
    axes[1].set_title("Monthly Mean Demand by Year: Winter & Summer Peaks")
    axes[1].set_ylabel("Mean Demand (MW)")
    axes[1].legend(title="Year", frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_mstl_decomposition(
    mstl_components: pd.DataFrame, mstl_summary: dict[str, Any], out_path: Path
) -> str:
    """Plot MSTL decomposition over a representative 6-week window with variance shares."""
    _apply_style()
    win = mstl_components.loc["2024-03-04":"2024-04-14"]
    shares = mstl_summary["variance_share_pct"]

    fig, axes = plt.subplots(5, 1, figsize=(14, 10.2), sharex=True)
    specs = [
        ("observed", "Observed Demand (MW)", "#111827"),
        ("trend", f"Trend (full-series variance share: {shares['trend']}%)", "#dc2626"),
        ("seasonal_24", f"24h Diurnal Seasonality ({shares['seasonal_24']}%)", "#2563eb"),
        ("seasonal_168", f"168h Weekly Seasonality ({shares['seasonal_168']}%)", "#059669"),
        ("resid", f"Remainder / Residual ({shares['resid']}%)", "#64748b"),
    ]
    for ax, (col, title, col_hex) in zip(axes, specs):
        ax.plot(win.index, win[col], color=col_hex, lw=1.0)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("MW")
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    fig.suptitle(
        "MSTL Time-Series Decomposition (Illustrative 6-Week Window: Mar–Apr 2024)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_acf_pacf(acf_res: dict[str, Any], out_path: Path) -> str:
    """Plot ACF and PACF up to 192 hourly lags with daily/weekly markers."""
    _apply_style()
    lags = np.arange(len(acf_res["acf"]))
    bound = acf_res["conf_bound_95"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 6.8), sharex=True)
    for ax, arr, title in [
        (axes[0], acf_res["acf"], "Autocorrelation Function (ACF) up to Lag 192 h"),
        (axes[1], acf_res["pacf"], "Partial Autocorrelation Function (PACF) up to Lag 192 h"),
    ]:
        ax.vlines(lags, [0], arr, color="#2563eb", lw=1.3)
        ax.plot(lags, arr, "o", color="#1d4ed8", ms=2.5)
        ax.axhspan(-bound, bound, color="#cbd5e1", alpha=0.45, label="95% white-noise bound")
        for mark, col in [(24, "#dc2626"), (48, "#d97706"), (168, "#059669")]:
            if mark <= lags[-1]:
                ax.axvline(mark, color=col, ls="--", lw=1.2, label=f"Lag {mark}h ({arr[mark]:.3f})")
        ax.set_title(title)
        ax.set_ylabel("Correlation")
        ax.legend(loc="upper right", ncol=4, fontsize=8.5, frameon=True)
    axes[1].set_xlabel("Lag (hours)")
    axes[1].set_xticks(range(0, int(lags[-1]) + 1, 24))
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_peak_demand_analysis(
    df: pd.DataFrame, daily_df: pd.DataFrame, peak_min: dict[str, Any], out_path: Path
) -> str:
    """Plot Load Duration Curve, top-5% peak-hour heatmap, and daily peak vs. mean."""
    _apply_style()
    obs = df.loc[~df["is_demand_imputed"]] if "is_demand_imputed" in df.columns else df
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # 1. Load Duration Curve
    sorted_mw = np.sort(obs[TARGET_COL].to_numpy())[::-1]
    pct_exceed = np.linspace(0, 100, len(sorted_mw))
    axes[0].plot(pct_exceed, sorted_mw, color="#1d4ed8", lw=2.0)
    axes[0].axvline(5.0, color="#dc2626", ls="--", lw=1.3, label=f"Top 5% (>= {peak_min['p95_peak_threshold_mw']} MW)")
    axes[0].fill_between(pct_exceed, sorted_mw, where=(pct_exceed <= 5.0), color="#fca5a5", alpha=0.55)
    axes[0].set_title("Load Duration Curve (Observed Hours)")
    axes[0].set_xlabel("Time Exceeded (%)")
    axes[0].set_ylabel("Demand (MW)")
    axes[0].legend(frameon=True)

    # 2. Top-5% peak hours concentration by month x hour
    p95 = float(obs[TARGET_COL].quantile(0.95))
    peak_slice = obs[obs[TARGET_COL] >= p95]
    heat = (
        peak_slice.assign(cnt=1)
        .pivot_table(index="month", columns="hour", values="cnt", aggfunc="sum", fill_value=0)
        .reindex(index=range(1, 13), columns=range(24), fill_value=0)
    )
    im = axes[1].imshow(heat.to_numpy(), aspect="auto", cmap="YlOrRd", origin="lower")
    axes[1].set_title("Top-5% Peak Hours Concentration (Month × Hour)")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Month")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].set_yticks(range(12))
    axes[1].set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    fig.colorbar(im, ax=axes[1], label="Hours >= P95")

    # 3. Daily Peak vs Daily Mean
    axes[2].plot(daily_df.index, daily_df["max_mw"], color="#dc2626", lw=0.9, label="Daily peak (MW)")
    axes[2].plot(daily_df.index, daily_df["mean_mw"], color="#2563eb", lw=0.9, label="Daily mean (MW)")
    axes[2].set_title("Daily Peak vs. Daily Mean Demand (2023–2025)")
    axes[2].set_ylabel("Demand (MW)")
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[2].legend(frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_exogenous_relationships(df: pd.DataFrame, out_path: Path) -> str:
    """Plot associations between demand and temperature, humidity, and holiday transitions."""
    _apply_style()
    obs = df.loc[~df["is_demand_imputed"]] if "is_demand_imputed" in df.columns else df
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # 1. Demand vs Temperature: evening peak (18-22) vs daytime/night
    sample = obs.sample(min(5000, len(obs)), random_state=42)
    eve_mask = sample["hour"].between(18, 22)
    axes[0].scatter(sample.loc[~eve_mask, "temperature_c"], sample.loc[~eve_mask, TARGET_COL], s=6, alpha=0.22, color="#64748b", label="Other hours")
    axes[0].scatter(sample.loc[eve_mask, "temperature_c"], sample.loc[eve_mask, TARGET_COL], s=8, alpha=0.35, color="#dc2626", label="Evening (18–22h)")
    # Binned median curve across 2C temperature bins
    t_bins = pd.cut(obs["temperature_c"], bins=np.arange(4, 48, 2))
    t_curve = obs.groupby(t_bins, observed=False).agg(t=("temperature_c", "mean"), d=(TARGET_COL, "mean")).dropna()
    axes[0].plot(t_curve["t"], t_curve["d"], color="#111827", lw=2.2, label="Binned mean")
    axes[0].axvline(26.0, color="#d97706", ls="--", lw=1.1, label="26 °C inflection")
    axes[0].set_title("Demand vs. Temperature (Empirical Association)")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Demand (MW)")
    axes[0].legend(fontsize=8, frameon=True)

    # 2. Humidity vs Demand stratified by temperature regime
    regimes = [
        ("Cool (<20 °C)", obs["temperature_c"] < 20, "#2563eb"),
        ("Mild (20–30 °C)", obs["temperature_c"].between(20, 30, inclusive="left"), "#059669"),
        ("Hot (>=30 °C)", obs["temperature_c"] >= 30, "#dc2626"),
    ]
    h_bins = pd.cut(obs["humidity_pct"], bins=np.arange(5, 105, 10))
    for label, mask, col in regimes:
        sub = obs[mask]
        grp = sub.groupby(h_bins.loc[sub.index], observed=False).agg(h=("humidity_pct", "mean"), d=(TARGET_COL, "mean")).dropna()
        axes[1].plot(grp["h"], grp["d"], marker="o", ms=3.5, lw=1.9, color=col, label=label)
    axes[1].set_title("Demand vs. Humidity by Temperature Regime")
    axes[1].set_xlabel("Relative Humidity (%)")
    axes[1].set_ylabel("Mean Demand (MW)")
    axes[1].legend(fontsize=8.5, frameon=True)

    # 3. Holiday vs Non-Holiday Weekday vs Day-After-Holiday
    daily_hol = df["is_holiday"].resample("D").max()
    after_dates = set(daily_hol[daily_hol.shift(1).fillna(0) == 1].index.date)
    obs_dates = pd.Series(obs.index.date, index=obs.index)
    after_mask = obs_dates.isin(after_dates) & (obs["is_holiday"] == 0)

    wd_prof = obs[(obs["is_holiday"] == 0) & (~obs["is_weekend"])].groupby("hour")[TARGET_COL].mean()
    hol_prof = obs[obs["is_holiday"] == 1].groupby("hour")[TARGET_COL].mean()
    after_prof = obs[after_mask].groupby("hour")[TARGET_COL].mean()

    axes[2].plot(wd_prof.index, wd_prof, lw=2.0, color="#1e293b", label="Non-holiday weekday")
    axes[2].plot(after_prof.index, after_prof, lw=1.9, ls="--", color="#2563eb", label="Day after holiday")
    axes[2].plot(hol_prof.index, hol_prof, lw=2.0, ls="-.", color="#dc2626", label="Holiday")
    axes[2].set_title("Holiday & Day-After-Holiday Diurnal Profiles")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("Mean Demand (MW)")
    axes[2].set_xticks(range(0, 24, 3))
    axes[2].legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_outliers_and_missing_intervals(df: pd.DataFrame, out_path: Path) -> str:
    """Visualize missing demand blocks and non-destructively flagged extreme observations."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))

    # 1. Full series with IQR & Hourly Mod-Z flags + vertical markers for missing blocks
    axes[0].plot(df.index, df[TARGET_COL], color="#94a3b8", lw=0.45, label="Hourly demand")
    iqr_pts = df[df["is_demand_outlier_iqr"]]
    hz_pts = df[df["is_demand_outlier_hourly_z"]]
    axes[0].scatter(iqr_pts.index, iqr_pts[TARGET_COL], s=14, color="#f59e0b", zorder=3, label=f"IQR fence flags ({len(iqr_pts)})")
    axes[0].scatter(hz_pts.index, hz_pts[TARGET_COL], s=42, color="#dc2626", marker="^", zorder=4, label=f"Hourly Mod-Z > 3.5 ({len(hz_pts)})")

    imp_pts = df[df["is_demand_imputed"]]
    for i, ts in enumerate(imp_pts.index):
        axes[0].axvline(ts, color="#2563eb", alpha=0.18, lw=1.2, label="Imputed SCADA gap hours (52)" if i == 0 else None)
    axes[0].set_title("Flagged Extremes and Missing-Data Blocks (2023–2025)")
    axes[0].set_ylabel("Demand (MW)")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0].legend(loc="upper left", fontsize=8, frameon=True)

    # 2. Missing hours by month across years
    imp_by_month = imp_pts.groupby(["month", "year"]).size().unstack(fill_value=0).reindex(index=range(1, 13), fill_value=0)
    imp_by_month.plot(kind="bar", stacked=True, ax=axes[1], color=["#2563eb", "#16a34a", "#dc2626"])
    axes[1].set_title("Distribution of Missing Demand Hours by Month & Year")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Missing Hours")
    axes[1].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], rotation=0)
    axes[1].legend(title="Year", frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase02_figures(
    df: pd.DataFrame,
    daily_df: pd.DataFrame,
    hourly_prof: pd.DataFrame,
    weekly_prof: pd.DataFrame,
    monthly_by_year: pd.DataFrame,
    seasonal_hourly: pd.DataFrame,
    mstl_components: pd.DataFrame,
    mstl_summary: dict[str, Any],
    acf_res: dict[str, Any],
    peak_min: dict[str, Any],
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate all Phase 02 EDA figures and return a mapping of chart name to file path."""
    out_dir = Path(figures_dir) if figures_dir is not None else REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    return {
        "01_complete_timeseries": plot_complete_timeseries(
            df, daily_df, out_dir / "01_complete_timeseries.png"
        ),
        "02_demand_distribution": plot_demand_distribution(
            df, out_dir / "02_demand_distribution.png"
        ),
        "03_hourly_and_seasonal_profiles": plot_hourly_and_seasonal_profiles(
            hourly_prof, seasonal_hourly, out_dir / "03_hourly_and_seasonal_profiles.png"
        ),
        "04_boxplots_hour_and_weekday": plot_boxplots_hour_and_weekday(
            df, out_dir / "04_boxplots_hour_and_weekday.png"
        ),
        "05_weekday_and_monthly_profiles": plot_weekday_and_monthly_profiles(
            weekly_prof, monthly_by_year, out_dir / "05_weekday_and_monthly_profiles.png"
        ),
        "06_mstl_decomposition": plot_mstl_decomposition(
            mstl_components, mstl_summary, out_dir / "06_mstl_decomposition.png"
        ),
        "07_acf_pacf": plot_acf_pacf(acf_res, out_dir / "07_acf_pacf.png"),
        "08_peak_demand_analysis": plot_peak_demand_analysis(
            df, daily_df, peak_min, out_dir / "08_peak_demand_analysis.png"
        ),
        "09_exogenous_relationships": plot_exogenous_relationships(
            df, out_dir / "09_exogenous_relationships.png"
        ),
        "10_outliers_and_missing_intervals": plot_outliers_and_missing_intervals(
            df, out_dir / "10_outliers_and_missing_intervals.png"
        ),
    }


BASELINE_COLORS: dict[str, str] = {
    "naive_persistence": "#64748b",
    "prev_day_same_hour": "#2563eb",
    "prev_week_same_hour": "#d97706",
    "seasonal_naive_daytype": "#059669",
    "seasonal_naive_4wk_avg": "#7c3aed",
}

BASELINE_SHORT_LABELS: dict[str, str] = {
    "naive_persistence": "Naive Persistence",
    "prev_day_same_hour": "Prev-Day Same-Hour",
    "prev_week_same_hour": "Prev-Week Same-Hour",
    "seasonal_naive_daytype": "Seasonal-Naive (Day-Type)",
    "seasonal_naive_4wk_avg": "Seasonal-Naive (4-Wk Avg)",
}


def plot_baseline_actual_vs_predicted(preds_primary: pd.DataFrame, out_path: Path) -> str:
    """Plot 24h-ahead actual vs. baseline predictions over holiday and winter-peak weeks."""
    _apply_style()
    windows = [
        ("2025-08-11", "2025-08-17", "Monsoon Week with Independence Day (15 Aug) & Recovery (16 Aug)"),
        ("2025-12-22", "2025-12-28", "Winter Peak Ramp Week (22–28 Dec 2025)"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.2))
    show_models = [
        "naive_persistence",
        "prev_day_same_hour",
        "prev_week_same_hour",
        "seasonal_naive_daytype",
    ]
    for ax, (start_d, end_d, title) in zip(axes, windows):
        w = preds_primary.loc[start_d:end_d]
        ax.plot(w.index, w["actual_mw"], color="#111827", lw=2.2, label="Actual Demand (MW)")
        for col in show_models:
            ls = ":" if col == "naive_persistence" else ("--" if col == "prev_day_same_hour" else "-")
            ax.plot(
                w.index,
                w[col],
                color=BASELINE_COLORS[col],
                ls=ls,
                lw=1.45,
                alpha=0.9,
                label=BASELINE_SHORT_LABELS[col],
            )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("Demand (MW)")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
        ax.legend(loc="upper left", ncol=5, fontsize=8.3, frameon=True)
    fig.suptitle("Phase 03 Baselines: Actual vs. 24h-Ahead Predictions (Holdout 2025)", y=1.01, fontsize=12)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_baseline_hourly_errors(hourly_metrics: pd.DataFrame, out_path: Path) -> str:
    """Plot MAE (MW) and MAPE (%) across hours 0..23 for every baseline."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for col in BASELINE_COLORS:
        sub = hourly_metrics[hourly_metrics["model"] == col].sort_values("hour")
        if sub.empty:
            continue
        axes[0].plot(
            sub["hour"],
            sub["mae_mw"],
            marker="o",
            ms=3.5,
            lw=1.9,
            color=BASELINE_COLORS[col],
            label=BASELINE_SHORT_LABELS[col],
        )
        axes[1].plot(
            sub["hour"],
            sub["mape_pct"],
            marker="o",
            ms=3.5,
            lw=1.9,
            color=BASELINE_COLORS[col],
            label=BASELINE_SHORT_LABELS[col],
        )
    for ax, ylabel, title in [
        (axes[0], "MAE (MW)", "Baseline Hourly MAE Across Day (2025 Observed Hours)"),
        (axes[1], "MAPE (%)", "Baseline Hourly MAPE Across Day (2025 Observed Hours)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(0, 24, 2))
        ax.legend(fontsize=8.3, frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_baseline_comparison(
    leaderboard_primary: pd.DataFrame,
    leaderboard_market: pd.DataFrame,
    out_path: Path,
) -> str:
    """Plot baseline metric comparison (MAE by cutoff, WAPE/MAPE, and MBE bias)."""
    _apply_style()
    order = list(leaderboard_primary.index)[::-1]
    labels = [BASELINE_SHORT_LABELS.get(m, m) for m in order]
    y = np.arange(len(order))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

    # 1. MAE comparison: primary (issue 23h) vs market cutoff (issue 12h)
    h = 0.36
    mae_23 = [leaderboard_primary.loc[m, "MAE (MW)"] for m in order]
    mae_12 = [leaderboard_market.loc[m, "MAE (MW)"] for m in order]
    axes[0].barh(y + h / 2, mae_23, height=h, color="#2563eb", label="Issue D-1 23:00")
    axes[0].barh(y - h / 2, mae_12, height=h, color="#93c5fd", label="Issue D-1 12:00")
    for i, (v23, v12) in enumerate(zip(mae_23, mae_12)):
        axes[0].text(v23 + 0.8, y[i] + h / 2, f"{v23:.1f}", va="center", fontsize=8)
        axes[0].text(v12 + 0.8, y[i] - h / 2, f"{v12:.1f}", va="center", fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_title("MAE (MW) by Forecast Issue Time")
    axes[0].set_xlabel("MAE (MW)")
    axes[0].set_xlim(0, max(mae_23 + mae_12) * 1.18)
    axes[0].legend(loc="upper right", fontsize=8.3, frameon=True)

    # 2. WAPE (%) vs MAPE (%) at primary issue time
    wape = [leaderboard_primary.loc[m, "WAPE (%)"] for m in order]
    mape = [leaderboard_primary.loc[m, "MAPE (%)"] for m in order]
    axes[1].barh(y + h / 2, wape, height=h, color="#059669", label="WAPE (%)")
    axes[1].barh(y - h / 2, mape, height=h, color="#6ee7b7", label="MAPE (%)")
    for i, (vw, vm) in enumerate(zip(wape, mape)):
        axes[1].text(vw + 0.25, y[i] + h / 2, f"{vw:.2f}%", va="center", fontsize=8)
        axes[1].text(vm + 0.25, y[i] - h / 2, f"{vm:.2f}%", va="center", fontsize=8)
    axes[1].set_title("WAPE vs. MAPE (Issue D-1 23:00)")
    axes[1].set_xlabel("Percentage Error (%)")
    axes[1].set_xlim(0, max(wape + mape) * 1.2)
    axes[1].legend(loc="upper right", fontsize=8.3, frameon=True)

    # 3. Mean Bias Error (pred - actual)
    mbe = [leaderboard_primary.loc[m, "MBE (MW)"] for m in order]
    bar_cols = ["#dc2626" if v < 0 else "#2563eb" for v in mbe]
    axes[2].barh(y, mbe, height=0.52, color=bar_cols, alpha=0.85)
    axes[2].axvline(0.0, color="#111827", lw=1.2)
    pad = max(abs(min(mbe)), abs(max(mbe)), 2.0) * 0.35
    axes[2].set_xlim(min(mbe) - pad, max(max(mbe), 0.0) + pad)
    for i, v in enumerate(mbe):
        offset = -0.3 if v < 0 else 0.3
        ha = "right" if v < 0 else "left"
        axes[2].text(v + offset, y[i], f"{v:+.2f}", va="center", ha=ha, fontsize=8.5)
    axes[2].set_title("Mean Bias Error (Pred - Actual)")
    axes[2].set_xlabel("MBE (MW)")

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_baseline_residual_distributions(
    preds_primary: pd.DataFrame,
    leaderboard_primary: pd.DataFrame,
    out_path: Path,
) -> str:
    """Plot residual (pred - actual) KDEs and boxplots across baselines."""
    _apply_style()
    obs = preds_primary.loc[preds_primary["is_observed"]].copy()
    models = list(leaderboard_primary.index)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for col in models:
        resid = obs[col] - obs["actual_mw"]
        resid.plot(
            kind="kde",
            ax=axes[0],
            lw=1.9,
            color=BASELINE_COLORS[col],
            label=f"{BASELINE_SHORT_LABELS[col]} (SD {resid.std():.1f} MW)",
        )
    axes[0].axvline(0.0, color="#111827", ls="--", lw=1.2)
    axes[0].set_title("Residual Density (Forecast - Actual, 2025 Observed)")
    axes[0].set_xlabel("Residual Error (MW)")
    axes[0].set_ylabel("Density")
    axes[0].set_xlim(-220, 220)
    axes[0].legend(fontsize=8.2, frameon=True)

    resid_groups = [(obs[col] - obs["actual_mw"]).to_numpy() for col in models]
    short_ticks = [BASELINE_SHORT_LABELS[col].replace(" ", "\n") for col in models]
    bp = axes[1].boxplot(
        resid_groups,
        tick_labels=short_ticks,
        patch_artist=True,
        medianprops=dict(color="#111827", lw=1.6),
        flierprops=dict(marker=".", markersize=2.2, alpha=0.25, markeredgecolor="#475569"),
    )
    for patch, col in zip(bp["boxes"], models):
        patch.set_facecolor(BASELINE_COLORS[col])
        patch.set_alpha(0.65)
    axes[1].axhline(0.0, color="#dc2626", ls="--", lw=1.2)
    axes[1].set_title("Residual Dispersion by Baseline Model")
    axes[1].set_ylabel("Residual Error (MW)")
    axes[1].tick_params(axis="x", labelsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase03_figures(
    preds_primary: pd.DataFrame,
    leaderboard_primary: pd.DataFrame,
    leaderboard_market: pd.DataFrame,
    hourly_metrics: pd.DataFrame,
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate all Phase 03 baseline comparison and diagnostic figures."""
    out_dir = Path(figures_dir) if figures_dir is not None else REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "11_baseline_actual_vs_predicted": plot_baseline_actual_vs_predicted(
            preds_primary, out_dir / "11_baseline_actual_vs_predicted.png"
        ),
        "12_baseline_hourly_errors": plot_baseline_hourly_errors(
            hourly_metrics, out_dir / "12_baseline_hourly_errors.png"
        ),
        "13_baseline_comparison": plot_baseline_comparison(
            leaderboard_primary, leaderboard_market, out_dir / "13_baseline_comparison.png"
        ),
        "14_baseline_residual_distributions": plot_baseline_residual_distributions(
            preds_primary, leaderboard_primary, out_dir / "14_baseline_residual_distributions.png"
        ),
    }


def plot_feature_correlations(corr_df: pd.DataFrame, out_path: Path) -> str:
    """Plot top training-only feature correlations with demand_mw and normalized ratio target."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))

    top_mw = corr_df.sort_values("pearson_demand_mw", key=lambda s: s.abs(), ascending=False).head(15).iloc[::-1]
    cols_mw = ["#2563eb" if v >= 0 else "#dc2626" for v in top_mw["pearson_demand_mw"]]
    axes[0].barh(top_mw["feature"], top_mw["pearson_demand_mw"], color=cols_mw, alpha=0.88)
    axes[0].axvline(0.0, color="#111827", lw=1.0)
    axes[0].set_xlim(-1.08, 1.08)
    axes[0].set_title("Top 15 Features Correlated with demand_mw (Train 2023–2024)")
    axes[0].set_xlabel("Pearson r")
    for idx, v in enumerate(top_mw["pearson_demand_mw"]):
        off = 0.02 if v >= 0 else -0.02
        ha = "left" if v >= 0 else "right"
        axes[0].text(v + off, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8)

    top_ratio = corr_df.sort_values("pearson_target_ratio", key=lambda s: s.abs(), ascending=False).head(15).iloc[::-1]
    cols_ratio = ["#059669" if v >= 0 else "#d97706" for v in top_ratio["pearson_target_ratio"]]
    axes[1].barh(top_ratio["feature"], top_ratio["pearson_target_ratio"], color=cols_ratio, alpha=0.88)
    axes[1].axvline(0.0, color="#111827", lw=1.0)
    axes[1].set_xlim(-1.08, 1.08)
    axes[1].set_title("Top 15 Features Correlated with Normalized Ratio (y / roll24)")
    axes[1].set_xlabel("Pearson r")
    for idx, v in enumerate(top_ratio["pearson_target_ratio"]):
        off = 0.02 if v >= 0 else -0.02
        ha = "left" if v >= 0 else "right"
        axes[1].text(v + off, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_cv_expanding_folds(
    eng_df: pd.DataFrame, folds_df: pd.DataFrame, out_path: Path
) -> str:
    """Visualize the 6 calendar-aligned expanding CV folds and untouched 2025 holdout."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 5.0))

    warmup_start = pd.Timestamp("2023-01-01", tz=eng_df.index.tz)
    warmup_end = eng_df.index.min()
    test_rows = eng_df.loc[eng_df["split"] == "test"]
    test_start = test_rows.index.min()
    test_end = test_rows.index.max()

    y_positions = np.arange(len(folds_df))
    for i, row in folds_df.iterrows():
        tr_s = pd.Timestamp(row["train_start"])
        tr_e = pd.Timestamp(row["train_end"])
        va_s = pd.Timestamp(row["val_start"])
        va_e = pd.Timestamp(row["val_end"])

        # Warmup window (Jan 2023)
        ax.barh(
            i,
            mdates.date2num(warmup_end) - mdates.date2num(warmup_start),
            left=mdates.date2num(warmup_start),
            height=0.58,
            color="#cbd5e1",
            label="Lag warmup (Jan 2023)" if i == 0 else None,
        )
        # Expanding Training block
        ax.barh(
            i,
            mdates.date2num(tr_e) - mdates.date2num(tr_s),
            left=mdates.date2num(tr_s),
            height=0.58,
            color="#2563eb",
            alpha=0.88,
            label="Expanding Training Window" if i == 0 else None,
        )
        # Calendar-aligned 24h Validation block
        ax.barh(
            i,
            mdates.date2num(va_e) - mdates.date2num(va_s),
            left=mdates.date2num(va_s),
            height=0.58,
            color="#f59e0b",
            alpha=0.92,
            label="24h-Aligned Validation Period" if i == 0 else None,
        )
        # Untouched Holdout Test block
        ax.barh(
            i,
            mdates.date2num(test_end) - mdates.date2num(test_start),
            left=mdates.date2num(test_start),
            height=0.58,
            color="#e2e8f0",
            edgecolor="#dc2626",
            hatch="///",
            linewidth=0.8,
            label="Untouched Holdout Test (2025)" if i == 0 else None,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(folds_df["period_label"].tolist())
    ax.set_ylim(len(folds_df) - 0.3, -0.7)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title(
        "DayAheadExpandingCV: Strictly Chronological, 24h-Aligned Expanding Folds",
        pad=28,
    )
    ax.set_xlabel("Timeline (Asia/Kolkata)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        fontsize=8.5,
        frameon=True,
    )
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_cv_period_comparison(fold_metrics_df: pd.DataFrame, out_path: Path) -> str:
    """Compare validation MAE (MW) and WAPE (%) across all 6 seasonal 2024 CV folds."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))

    cv_colors = {
        "seasonal_naive_daytype": "#059669",
        "prev_day_same_hour": "#2563eb",
        "prev_week_same_hour": "#d97706",
        "ridge_raw_mw": "#dc2626",
        "ridge_ratio": "#7c3aed",
    }
    cv_labels = {
        "seasonal_naive_daytype": "Seasonal-Naive (Day-Type)",
        "prev_day_same_hour": "Prev-Day Same-Hour",
        "prev_week_same_hour": "Prev-Week Same-Hour",
        "ridge_raw_mw": "Ridge (Raw MW Target)",
        "ridge_ratio": "Ridge (Ratio Target)",
    }

    short_periods = [
        "F1: Jan-Feb\n(Winter)",
        "F2: Mar-Apr\n(Spring)",
        "F3: May-Jun\n(Heat)",
        "F4: Jul-Aug\n(Monsoon)",
        "F5: Sep-Oct\n(Post-Mon)",
        "F6: Nov-Dec\n(W. Peak)",
    ]

    for model_name, col_hex in cv_colors.items():
        sub = fold_metrics_df[fold_metrics_df["model"] == model_name].sort_values("fold_id")
        if sub.empty:
            continue
        axes[0].plot(
            sub["fold_id"],
            sub["MAE (MW)"],
            marker="o",
            lw=2.0,
            color=col_hex,
            label=cv_labels[model_name],
        )
        axes[1].plot(
            sub["fold_id"],
            sub["WAPE (%)"],
            marker="o",
            lw=2.0,
            color=col_hex,
            label=cv_labels[model_name],
        )

    for ax, ylabel, title in [
        (axes[0], "Validation MAE (MW)", "Expanding-Window CV: MAE Across 2024 Seasonal Periods"),
        (axes[1], "Validation WAPE (%)", "Expanding-Window CV: WAPE Across 2024 Seasonal Periods"),
    ]:
        ax.set_xticks(range(1, 7))
        ax.set_xticklabels(short_periods, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8.3, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase05_figures(
    eng_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate Phase 05 time-series cross-validation diagnostic figures."""
    out_dir = Path(figures_dir) if figures_dir is not None else REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "16_cv_expanding_folds": plot_cv_expanding_folds(
            eng_df, folds_df, out_dir / "16_cv_expanding_folds.png"
        ),
        "17_cv_period_comparison": plot_cv_period_comparison(
            fold_metrics_df, out_dir / "17_cv_period_comparison.png"
        ),
    }


def plot_gbdt_cv_comparison(
    comparison_table: pd.DataFrame, experiments_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot Phase 06 CV MAE, WAPE, and total CV fit time across baselines and GBDT strategies."""
    _apply_style()
    ordered = comparison_table.sort_values("MAE (MW)", ascending=False)
    models = list(ordered.index)
    y = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))

    def _bar_col(m: str) -> str:
        if m in ("seasonal_naive_daytype", "prev_day_same_hour", "prev_week_same_hour"):
            return "#64748b"
        if m.startswith("ridge"):
            return "#d97706"
        if "raw_mw" in m:
            return "#ef4444"
        if "rf_" in m:
            return "#8b5cf6"
        return "#2563eb"

    colors = [_bar_col(m) for m in models]

    axes[0].barh(y, ordered["MAE (MW)"], color=colors, alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models, fontsize=8.8)
    axes[0].set_title("2024 CV Out-of-Fold MAE (MW)")
    axes[0].set_xlabel("MAE (MW) — lower is better")
    axes[0].set_xlim(0, ordered["MAE (MW)"].max() * 1.22)
    for i, v in enumerate(ordered["MAE (MW)"]):
        axes[0].text(v + 0.25, i, f"{v:.2f}", va="center", fontsize=8.2)

    axes[1].barh(y, ordered["WAPE (%)"], color=colors, alpha=0.88)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_title("2024 CV Out-of-Fold WAPE (%)")
    axes[1].set_xlabel("WAPE (%) — lower is better")
    axes[1].set_xlim(0, ordered["WAPE (%)"].max() * 1.22)
    for i, v in enumerate(ordered["WAPE (%)"]):
        axes[1].text(v + 0.06, i, f"{v:.2f}%", va="center", fontsize=8.2)

    exp_ord = experiments_df.sort_values("MAE (MW)", ascending=False)
    y_exp = np.arange(len(exp_ord))
    axes[2].barh(y_exp, exp_ord["cv_total_fit_seconds"], color="#059669", alpha=0.85)
    axes[2].set_yticks(y_exp)
    axes[2].set_yticklabels(exp_ord["model_id"], fontsize=8.5)
    axes[2].set_title("Total 6-Fold CV Fit Time (Seconds)")
    axes[2].set_xlabel("Wall-Clock Seconds")
    axes[2].set_xlim(0, max(exp_ord["cv_total_fit_seconds"].max(), 1.0) * 1.25)
    for i, v in enumerate(exp_ord["cv_total_fit_seconds"]):
        axes[2].text(v + 0.15, i, f"{v:.1f}s", va="center", fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_gbdt_actual_vs_predicted_cv(
    oof_df: pd.DataFrame, best_gbdt_id: str, out_path: Path
) -> str:
    """Plot actual vs best GBDT vs Ridge vs best baseline across key 2024 CV weeks."""
    _apply_style()
    windows = [
        ("2024-01-08", "2024-01-14", "Fold 1 (Winter Jan 2024): Where Linear Ridge Biased Low vs GBDT"),
        ("2024-08-12", "2024-08-18", "Fold 4 (Monsoon + Independence Day 15 Aug): GBDT vs Baseline"),
        ("2024-12-23", "2024-12-29", "Fold 6 (Winter Peak + Christmas 25 Dec): GBDT vs Baseline"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10.5))
    for ax, (s, e, title) in zip(axes, windows):
        w = oof_df.loc[s:e]
        ax.plot(w.index, w["actual_mw"], color="#111827", lw=2.2, label="Actual Demand (MW)")
        ax.plot(
            w.index,
            w[best_gbdt_id],
            color="#2563eb",
            lw=1.8,
            label=f"Best GBDT ({best_gbdt_id})",
        )
        if "ridge_raw_mw" in w.columns:
            ax.plot(
                w.index,
                w["ridge_raw_mw"],
                color="#dc2626",
                ls=":",
                lw=1.5,
                label="Ridge (Raw MW)",
            )
        ax.plot(
            w.index,
            w["seasonal_naive_daytype"],
            color="#059669",
            ls="--",
            lw=1.4,
            alpha=0.85,
            label="Baseline (Seasonal-Naive Day-Type)",
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("Demand (MW)")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
        ax.legend(loc="upper left", ncol=4, fontsize=8.3, frameon=True)

    fig.suptitle("Phase 06 Out-of-Fold CV Predictions vs. Actual Demand (2024)", y=1.01, fontsize=12)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_gbdt_cv_fold_and_horizon_errors(
    fold_metrics_df: pd.DataFrame,
    hourly_metrics_df: pd.DataFrame,
    best_gbdt_id: str,
    out_path: Path,
) -> str:
    """Plot per-fold MAE across Folds 1-6 and hourly MAE across hours 0..23."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.9))

    show_models = [
        ("seasonal_naive_daytype", "Baseline (Seasonal-Naive)", "#64748b", "--"),
        ("ridge_raw_mw", "Ridge (Raw MW)", "#d97706", ":"),
        ("hgbr_global_raw_mw", "HistGBR (Global Raw MW)", "#ef4444", "-."),
        ("hgbr_per_horizon_24_ratio", "HistGBR (24 Horizon Models)", "#059669", "-"),
        ("hgbr_direct_multioutput_24d_ratio", "HistGBR (Direct 24-Output)", "#7c3aed", "-"),
        (best_gbdt_id, f"Best ({best_gbdt_id})", "#2563eb", "-"),
    ]
    # Deduplicate if best_gbdt_id is already listed
    seen: set[str] = set()
    unique_specs = []
    for item in show_models:
        if item[0] not in seen:
            seen.add(item[0])
            unique_specs.append(item)

    short_folds = ["F1\nJan-Feb", "F2\nMar-Apr", "F3\nMay-Jun", "F4\nJul-Aug", "F5\nSep-Oct", "F6\nNov-Dec"]
    for mid, label, col, ls in unique_specs:
        sub_f = fold_metrics_df[fold_metrics_df["model_id"] == mid].sort_values("fold_id")
        if not sub_f.empty:
            axes[0].plot(sub_f["fold_id"], sub_f["MAE (MW)"], marker="o", ms=4, lw=1.9, ls=ls, color=col, label=label)
        sub_h = hourly_metrics_df[hourly_metrics_df["model"] == mid].sort_values("hour")
        if not sub_h.empty:
            axes[1].plot(sub_h["hour"], sub_h["mae_mw"], marker="o", ms=3.5, lw=1.9, ls=ls, color=col, label=label)

    axes[0].set_xticks(range(1, 7))
    axes[0].set_xticklabels(short_folds, fontsize=8.5)
    axes[0].set_title("Validation MAE Across 2024 Seasonal Folds")
    axes[0].set_ylabel("MAE (MW)")
    axes[0].legend(fontsize=8, frameon=True)

    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_title("Validation MAE by Target Hour (2024 Pooled OOF)")
    axes[1].set_xlabel("Target Hour of Day (Forecast Horizon h+1)")
    axes[1].set_ylabel("MAE (MW)")
    axes[1].legend(fontsize=8, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase06_figures(
    oof_df: pd.DataFrame,
    comparison_table: pd.DataFrame,
    experiments_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    hourly_metrics_df: pd.DataFrame,
    best_gbdt_id: str,
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate Phase 06 gradient boosting comparison and diagnostic plots."""
    out_dir = Path(figures_dir) if figures_dir is not None else REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "18_gbdt_cv_comparison": plot_gbdt_cv_comparison(
            comparison_table, experiments_df, out_dir / "18_gbdt_cv_comparison.png"
        ),
        "19_gbdt_actual_vs_predicted_cv": plot_gbdt_actual_vs_predicted_cv(
            oof_df, best_gbdt_id, out_dir / "19_gbdt_actual_vs_predicted_cv.png"
        ),
        "20_gbdt_cv_fold_and_horizon_errors": plot_gbdt_cv_fold_and_horizon_errors(
            fold_metrics_df, hourly_metrics_df, best_gbdt_id, out_dir / "20_gbdt_cv_fold_and_horizon_errors.png"
        ),
    }


def plot_hpo_search_trajectory(trials_df: pd.DataFrame, out_path: Path) -> str:
    """Plot hyperparameter search trajectory (MAE vs trial order) and cost vs accuracy."""
    _apply_style()
    ordered = trials_df.sort_values("trial_id").copy()
    ordered["best_so_far_mae"] = ordered["MAE (MW)"].cummin()

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

    for fam, col, marker in [
        ("HistGradientBoostingRegressor", "#2563eb", "o"),
        ("GradientBoostingRegressor", "#d97706", "s"),
    ]:
        sub = ordered[(ordered["family"] == fam) & (~ordered["is_untuned_baseline"])]
        if not sub.empty:
            axes[0].scatter(sub["trial_id"], sub["MAE (MW)"], color=col, marker=marker, s=46, alpha=0.85, label=f"{fam} trial")
            axes[1].scatter(sub["cv_total_fit_seconds"], sub["MAE (MW)"], color=col, marker=marker, s=46, alpha=0.85, label=fam)

        unt = ordered[(ordered["family"] == fam) & (ordered["is_untuned_baseline"])]
        if not unt.empty:
            axes[0].scatter(unt["trial_id"], unt["MAE (MW)"], color="#111827", marker="D", s=65, zorder=5, label=f"{fam} untuned" if fam == "HistGradientBoostingRegressor" else None)

    axes[0].plot(ordered["trial_id"], ordered["best_so_far_mae"], color="#059669", lw=2.0, ls="--", label="Best-so-far frontier")
    axes[0].set_title("Hyperparameter Optimization Trajectory (2024 CV)")
    axes[0].set_xlabel("Trial ID")
    axes[0].set_ylabel("Pooled 2024 CV MAE (MW)")
    axes[0].legend(fontsize=8.2, frameon=True)

    best_row = trials_df.iloc[0]
    axes[1].scatter(best_row["cv_total_fit_seconds"], best_row["MAE (MW)"], color="#059669", marker="*", s=160, zorder=6, label=f"Best Trial #{int(best_row['trial_id'])} ({best_row['MAE (MW)']:.3f} MW)")
    axes[1].set_title("Compute Cost vs. Validation Accuracy Trade-Off")
    axes[1].set_xlabel("Total 6-Fold CV Fit Time (Seconds)")
    axes[1].set_ylabel("Pooled 2024 CV MAE (MW)")
    axes[1].legend(fontsize=8.2, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_hpo_before_after(
    fold_comparison_df: pd.DataFrame, before_after_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot untuned vs tuned fold-by-fold MAE and overall before-after leaderboard."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

    x = np.arange(len(fold_comparison_df))
    w = 0.36
    axes[0].bar(x - w / 2, fold_comparison_df["untuned_hgbr_mae_mw"], width=w, color="#93c5fd", label="Untuned HistGBR (Phase 06)")
    axes[0].bar(x + w / 2, fold_comparison_df["tuned_best_mae_mw"], width=w, color="#2563eb", label="Best Tuned Model (Phase 07)")
    short_f = ["F1\nJan-Feb", "F2\nMar-Apr", "F3\nMay-Jun", "F4\nJul-Aug", "F5\nSep-Oct", "F6\nNov-Dec"]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_f, fontsize=8.5)
    axes[0].set_ylabel("Validation MAE (MW)")
    axes[0].set_title("Before vs. After Tuning Across 2024 Seasonal Folds")
    axes[0].legend(fontsize=8.5, frameon=True)

    ba_ord = before_after_df.sort_values("MAE (MW)", ascending=False)
    y = np.arange(len(ba_ord))
    cols = ["#059669" if t else ("#64748b" if f == "Reference" else "#94a3b8") for t, f in zip(ba_ord["tuned"], ba_ord["family"])]
    axes[1].barh(y, ba_ord["MAE (MW)"], color=cols, alpha=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ba_ord["label"], fontsize=8.5)
    axes[1].set_xlabel("Pooled 2024 CV MAE (MW)")
    axes[1].set_title("Before-and-After Tuning Comparison")
    axes[1].set_xlim(0, ba_ord["MAE (MW)"].max() * 1.2)
    for i, v in enumerate(ba_ord["MAE (MW)"]):
        axes[1].text(v + 0.25, i, f"{v:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase07_figures(
    trials_df: pd.DataFrame,
    fold_comparison_df: pd.DataFrame,
    before_after_df: pd.DataFrame,
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate Phase 07 hyperparameter optimization charts."""
    out_dir = Path(figures_dir) if figures_dir is not None else REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "21_hpo_search_trajectory": plot_hpo_search_trajectory(
            trials_df, out_dir / "21_hpo_search_trajectory.png"
        ),
        "22_hpo_before_after_and_hyperparams": plot_hpo_before_after(
            fold_comparison_df, before_after_df, out_dir / "22_hpo_before_after_and_hyperparams.png"
        ),
    }


def plot_error_residual_timeseries(
    obs_df: pd.DataFrame, worst_days_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot 2024 hourly residuals (pred - actual) with 7-day rolling bias and top failure dates."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14.5, 4.8))
    err = obs_df["error_mw"]
    ax.plot(err.index, err, color="#64748b", lw=0.45, alpha=0.45, label="Hourly residual (pred - actual MW)")
    rolling_bias = err.rolling("7D", min_periods=24).mean()
    ax.plot(rolling_bias.index, rolling_bias, color="#b91c1c", lw=1.6, label="7-day rolling bias (MBE)")
    ax.axhline(0.0, color="#111827", lw=1.0, ls="--")

    # Mark fold boundaries (start of folds 2..6)
    for dt_str in ("2024-03-01", "2024-05-01", "2024-07-01", "2024-09-01", "2024-11-01"):
        ts = pd.Timestamp(dt_str, tz=obs_df.index.tz)
        ax.axvline(ts, color="#94a3b8", lw=0.8, ls=":", alpha=0.85)

    # Annotate top 4 worst days cleanly at peak residual timestamp
    for idx, row in worst_days_df.head(4).iterrows():
        day_slice = obs_df.loc[obs_df["date"] == row["date"]]
        if day_slice.empty:
            continue
        peak_ts = day_slice["abs_error_mw"].idxmax()
        peak_val = float(day_slice.loc[peak_ts, "error_mw"])
        ax.scatter([peak_ts], [peak_val], color="#dc2626", s=36, zorder=5)
        offset = (36, -6) if peak_val > 55 else ((0, 12) if peak_val >= 0 else (0, -22))
        ax.annotate(
            f"{row['date']}\n({peak_val:+.0f} MW)",
            xy=(peak_ts, peak_val),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color="#991b1b",
            fontweight="bold",
        )

    ax.set_ylim(-84, 82)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_title("2024 Out-of-Fold Residual Time Series Across 6 Expanding CV Folds")
    ax.set_xlabel("2024 Calendar Month (Dotted lines = CV Fold Boundaries)")
    ax.set_ylabel("Residual Error = Pred - Actual (MW)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_error_actual_vs_predicted(obs_df: pd.DataFrame, out_path: Path) -> str:
    """Plot actual vs predicted scatter with conditional bias plus two extreme episode overlays."""
    _apply_style()
    fig = plt.figure(figsize=(15.0, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.42, wspace=0.22)
    ax_sc = fig.add_subplot(gs[:, 0])
    ax_storm = fig.add_subplot(gs[0, 1])
    ax_holi = fig.add_subplot(gs[1, 1])

    normal = obs_df.loc[obs_df["abs_error_mw"] < 30.0]
    severe = obs_df.loc[obs_df["abs_error_mw"] >= 30.0]
    ax_sc.scatter(normal["actual_mw"], normal["tuned_best_mw"], s=6, alpha=0.22, color="#2563eb", label="|Error| < 30 MW")
    ax_sc.scatter(severe["actual_mw"], severe["tuned_best_mw"], s=14, alpha=0.75, color="#dc2626", label=f"|Error| >= 30 MW (n={len(severe)})")

    lims = [160, 660]
    ax_sc.plot(lims, lims, color="#111827", lw=1.2, ls="--", label="Perfect 1:1")
    ax_sc.plot(lims, [v + 30 for v in lims], color="#94a3b8", lw=0.8, ls=":")
    ax_sc.plot(lims, [v - 30 for v in lims], color="#94a3b8", lw=0.8, ls=":")

    # Binned mean prediction curve showing extreme-peak compression
    bins = np.linspace(obs_df["actual_mw"].min(), obs_df["actual_mw"].max(), 14)
    cat = pd.cut(obs_df["actual_mw"], bins=bins, include_lowest=True)
    bm = obs_df.groupby(cat, observed=True).agg(x=("actual_mw", "mean"), y=("tuned_best_mw", "mean")).dropna()
    ax_sc.plot(bm["x"], bm["y"], color="#059669", lw=2.0, marker="o", ms=3.5, label="Binned conditional mean")

    ax_sc.set_xlim(lims)
    ax_sc.set_ylim(lims)
    ax_sc.set_title("Actual vs. Predicted Hourly Demand (2024 CV)")
    ax_sc.set_xlabel("Actual Demand (MW)")
    ax_sc.set_ylabel("Predicted Demand (MW)")
    ax_sc.legend(loc="upper left", fontsize=8.0, frameon=True)

    for ax_ep, start_s, end_s, title_s in [
        (ax_storm, "2024-07-04 00:00", "2024-07-06 23:00", "Monsoon Cooling Storm Shock (Jul 04–06)"),
        (ax_holi, "2024-03-24 00:00", "2024-03-26 23:00", "Holi Holiday Over-Forecast & Rebound Miss (Mar 24–26)"),
    ]:
        sub = obs_df.loc[start_s:end_s]
        ax_ep.plot(sub.index, sub["actual_mw"], color="#111827", lw=1.6, label="Actual MW")
        ax_ep.plot(sub.index, sub["tuned_best_mw"], color="#2563eb", lw=1.5, ls="--", label="Tuned GBR MW")
        ax_ep.xaxis.set_major_locator(mdates.DayLocator())
        ax_ep.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax_ep.set_title(title_s, fontsize=9.8)
        ax_ep.set_ylabel("Demand (MW)", fontsize=8.8)
        ax_ep.legend(loc="upper right", fontsize=7.5, frameon=True)

    return _save_fig(fig, out_path)


def plot_error_by_hour_heatmap(
    horizon_df: pd.DataFrame, hm_hw_mae: pd.DataFrame, hm_hm_mae: pd.DataFrame, out_path: Path
) -> str:
    """Plot horizon error profile and Hour x Weekday / Hour x Month MAE heatmaps."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0, 1.25]})

    h = horizon_df["forecast_horizon_h"]
    axes[0].plot(h, horizon_df["MAE (MW)"], color="#2563eb", marker="o", ms=4, lw=1.8, label="MAE (MW)")
    axes[0].plot(h, horizon_df["RMSE (MW)"], color="#7c3aed", marker="s", ms=3.5, lw=1.4, ls="--", label="RMSE (MW)")
    axes[0].plot(h, horizon_df["MBE (MW)"].abs(), color="#dc2626", lw=1.2, ls=":", label="|Bias (MBE)| (MW)")
    axes[0].axvspan(19, 22, color="#fee2e2", alpha=0.55, label="Evening peak (18–21h)")
    axes[0].set_title("Error by Forecast Horizon (Issue=23:00)")
    axes[0].set_xlabel("Forecast Horizon h (1=00:00 .. 24=23:00)")
    axes[0].set_ylabel("Error (MW)")
    axes[0].set_xticks([1, 4, 8, 12, 16, 19, 22, 24])
    axes[0].legend(loc="upper left", fontsize=7.8, frameon=True)

    im1 = axes[1].imshow(hm_hw_mae.values, aspect="auto", cmap="YlOrRd", vmin=5, vmax=22)
    axes[1].set_title("Mean MAE (MW): Hour × Weekday")
    axes[1].set_xticks(np.arange(hm_hw_mae.shape[1]))
    axes[1].set_xticklabels([c[:3] for c in hm_hw_mae.columns], fontsize=8.5)
    axes[1].set_yticks(np.arange(0, 24, 2))
    axes[1].set_ylabel("Hour of Day")
    fig.colorbar(im1, ax=axes[1], shrink=0.82, pad=0.03)

    im2 = axes[2].imshow(hm_hm_mae.values, aspect="auto", cmap="YlOrRd", vmin=5, vmax=24)
    axes[2].set_title("Mean MAE (MW): Hour × Month")
    axes[2].set_xticks(np.arange(hm_hm_mae.shape[1]))
    axes[2].set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], fontsize=8.5)
    axes[2].set_yticks(np.arange(0, 24, 2))
    axes[2].set_xlabel("2024 Month")
    fig.colorbar(im2, ax=axes[2], shrink=0.82, pad=0.03)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_error_weekday_and_holidays(
    weekday_df: pd.DataFrame,
    holiday_df: pd.DataFrame,
    per_holiday_df: pd.DataFrame,
    out_path: Path,
) -> str:
    """Plot day-of-week errors alongside holiday transition & per-holiday bias breakdown."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: Weekday MAE & MBE
    x = np.arange(len(weekday_df))
    w = 0.38
    axes[0].bar(x - w / 2, weekday_df["MAE (MW)"], width=w, color="#2563eb", label="MAE (MW)")
    axes[0].bar(x + w / 2, weekday_df["MBE (MW)"].abs(), width=w, color="#f59e0b", label="|MBE Bias| (MW)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([d[:3] for d in weekday_df["weekday_name"]], fontsize=8.5)
    axes[0].set_title("Error by Day of Week (2024 CV)")
    axes[0].set_ylabel("MW")
    axes[0].legend(fontsize=8.2, frameon=True)

    # Panel 2: Holiday transition category
    xh = np.arange(len(holiday_df))
    axes[1].bar(xh - w / 2, holiday_df["MAE (MW)"], width=w, color="#7c3aed", label="MAE (MW)")
    axes[1].bar(xh + w / 2, holiday_df["MBE (MW)"], width=w, color=["#64748b", "#94a3b8", "#dc2626", "#059669"], label="Signed MBE (MW)")
    axes[1].axhline(0.0, color="#111827", lw=0.8)
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(["Regular", "Day-Before", "Holiday", "Day-After"], rotation=15, fontsize=8.5)
    axes[1].set_title("Holiday Transition Asymmetry")
    axes[1].set_ylabel("MW (Signed MBE = Pred - Actual)")
    axes[1].legend(fontsize=8.2, frameon=True)

    # Panel 3: Per-holiday 2024 MAE vs MBE
    xp = np.arange(len(per_holiday_df))
    axes[2].barh(xp - 0.18, per_holiday_df["MAE (MW)"], height=0.35, color="#2563eb", label="MAE (MW)")
    axes[2].barh(xp + 0.18, per_holiday_df["MBE (MW)"], height=0.35, color="#dc2626", alpha=0.85, label="MBE (MW)")
    axes[2].axvline(0.0, color="#111827", lw=0.8)
    axes[2].set_yticks(xp)
    axes[2].set_yticklabels(per_holiday_df["date"], fontsize=8.5)
    axes[2].set_title("Individual 2024 Holidays: MAE vs. Bias")
    axes[2].set_xlabel("Error (MW)")
    axes[2].legend(fontsize=8.2, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_error_month_and_regime(
    month_df: pd.DataFrame, regime_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot monthly MAE/WAPE + YoY shift alongside demand-quantile error regime."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 4.8))

    xm = np.arange(len(month_df))
    bars = axes[0].bar(xm, month_df["MAE (MW)"], color="#2563eb", alpha=0.85, label="Monthly MAE (MW)")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8.5)
    axes[0].set_ylabel("MAE (MW)", color="#1e3a8a")
    axes[0].set_ylim(0, 16.5)
    axes[0].set_title("Monthly Error, WAPE & YoY Growth Shift (2024 vs 2023)")

    ax2 = axes[0].twinx()
    ax2.plot(xm, month_df["WAPE (%)"], color="#dc2626", marker="o", ms=4.5, lw=1.8, label="WAPE (%)")
    ax2.plot(xm, month_df["yoy_growth_pct"], color="#059669", marker="^", ms=4.5, lw=1.4, ls="--", label="YoY Load Growth (%)")
    ax2.set_ylim(1.0, 8.2)
    ax2.set_ylabel("Percentage (%)")
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.8, frameon=True)

    xr = np.arange(len(regime_df))
    w = 0.36
    axes[1].bar(xr - w / 2, regime_df["MAE (MW)"], width=w, color="#2563eb", label="MAE (MW)")
    axes[1].bar(xr + w / 2, regime_df["MBE (MW)"], width=w, color="#dc2626", alpha=0.85, label="Signed MBE (MW)")
    axes[1].axhline(0.0, color="#111827", lw=0.8)
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(["Low\n(<=P10)", "Mid-Range\n(P10-P90)", "High Peak\n(P90-P95)", "Extreme Peak\n(>=P95)"], fontsize=8.5)
    axes[1].set_ylabel("MW")
    axes[1].set_title("Error & Negative Bias Escalation Across Demand Regimes")
    axes[1].legend(fontsize=8.2, frameon=True)
    for i, (mae_v, mbe_v) in enumerate(zip(regime_df["MAE (MW)"], regime_df["MBE (MW)"])):
        axes[1].text(i - w / 2, mae_v + 0.4, f"{mae_v:.1f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, mbe_v - 1.5 if mbe_v < 0 else mbe_v + 0.5, f"{mbe_v:+.1f}", ha="center", fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_worst_forecast_days(
    obs_df: pd.DataFrame, worst_days_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot Top 12 worst forecast days by MAE and 4 contrasting hourly case-study curves."""
    _apply_style()
    fig = plt.figure(figsize=(16.5, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.28, hspace=0.38)
    ax_bar = fig.add_subplot(gs[:, 0])

    cat_colors = {
        "Unpredicted Weather Shock (Missing Forecast)": "#dc2626",
        "Holiday Calendar Abstraction": "#7c3aed",
        "Post-Holiday Rebound & Level Lag": "#a855f7",
        "Upstream D-1 Telemetry Gap & Level Jump": "#d97706",
        "Same-Daytype Saturation Anchor": "#0284c7",
        "Unmeasured Demand Regime Shift": "#475569",
    }

    wd = worst_days_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(wd))
    colors = [cat_colors.get(c, "#64748b") for c in wd["failure_category"]]
    ax_bar.barh(y_pos, wd["MAE (MW)"], color=colors, alpha=0.9)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"{d} ({w[:3]})" for d, w in zip(wd["date"], wd["weekday"])], fontsize=8.5)
    ax_bar.set_xlabel("Daily MAE (MW)")
    ax_bar.set_title("Top 12 Worst Forecast Days (2024 CV)")
    ax_bar.set_xlim(0, wd["MAE (MW)"].max() * 1.28)
    for i, (mae_v, mbe_v) in enumerate(zip(wd["MAE (MW)"], wd["MBE (MW)"])):
        ax_bar.text(mae_v + 0.4, i, f"{mae_v:.1f} (MBE {mbe_v:+.1f})", va="center", fontsize=7.8)

    # Compact legend placed cleanly below bar chart to avoid covering bottom labels
    seen = {}
    for c in wd["failure_category"]:
        if c not in seen:
            seen[c] = ax_bar.barh([0], [0], color=cat_colors.get(c, "#64748b"), label=c)
    ax_bar.legend(
        handles=list(seen.values()),
        labels=list(seen.keys()),
        loc="upper center",
        bbox_to_anchor=(0.45, -0.10),
        ncol=1,
        fontsize=7.5,
        frameon=True,
    )

    # 4 contrasting episode dates
    episodes = [
        ("2024-07-05", "Storm Cooling Drop (MAE 35.5 MW)"),
        ("2024-07-18", "Heat Rebound +3.3C (MAE 31.1 MW)"),
        ("2024-03-25", "Holi Holiday Miss (MAE 23.1 MW)"),
        ("2024-11-20", "Post-Gap Level Jump (MAE 26.6 MW)"),
    ]
    sub_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
    for ax_s, (d_str, sub_title) in zip(sub_axes, episodes):
        sub = obs_df.loc[obs_df["date"] == d_str]
        ax_s.plot(sub["hour"], sub["actual_mw"], color="#111827", lw=1.7, label="Actual")
        ax_s.plot(sub["hour"], sub["tuned_best_mw"], color="#2563eb", lw=1.5, ls="--", label="Predicted")
        ax_s.plot(sub["hour"], sub["seasonal_naive_daytype"], color="#94a3b8", lw=1.0, ls=":", label="Naive")
        ax_s.set_title(f"{d_str}: {sub_title}", fontsize=9.2)
        ax_s.set_xticks([0, 6, 12, 18, 23])
        ax_s.set_ylabel("MW", fontsize=8.5)
        ax_s.legend(loc="upper left", fontsize=7.0, frameon=True)

    return _save_fig(fig, out_path)


def plot_error_distribution_and_drivers(
    obs_df: pd.DataFrame,
    weather_shock_df: pd.DataFrame,
    attribution_df: pd.DataFrame,
    out_path: Path,
) -> str:
    """Plot prediction error histogram, weather-shock response, and extreme error attribution."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    err = obs_df["error_mw"]
    axes[0].hist(err, bins=55, color="#2563eb", alpha=0.75, edgecolor="white")
    axes[0].axvline(0.0, color="#111827", lw=1.2, ls="--", label="Zero error")
    axes[0].axvline(err.mean(), color="#dc2626", lw=1.5, label=f"Mean MBE ({err.mean():+.2f} MW)")
    p5, p95 = err.quantile([0.05, 0.95])
    axes[0].axvline(p5, color="#64748b", lw=1.0, ls=":", label=f"P5/P95 ({p5:.1f}/{p95:.1f})")
    axes[0].axvline(p95, color="#64748b", lw=1.0, ls=":")
    axes[0].set_title("2024 Residual Distribution (n=8,774h)")
    axes[0].set_xlabel("Residual = Pred - Actual (MW)")
    axes[0].set_ylabel("Hourly Count")
    axes[0].legend(fontsize=8.0, frameon=True)

    xw = np.arange(len(weather_shock_df))
    w = 0.36
    axes[1].bar(xw - w / 2, weather_shock_df["MAE (MW)"], width=w, color="#0284c7", label="MAE (MW)")
    axes[1].bar(xw + w / 2, weather_shock_df["MBE (MW)"], width=w, color="#dc2626", alpha=0.85, label="MBE (MW)")
    axes[1].axhline(0.0, color="#111827", lw=0.8)
    axes[1].set_xticks(xw)
    axes[1].set_xticklabels(["<=-2.5C", "(-2.5,-1]", "Calm", "(1,2.5]", ">+2.5C"], fontsize=8.5)
    axes[1].set_title("Unpredicted Weather Shock (Day D - Day D-1 Temp)")
    axes[1].set_ylabel("MW")
    axes[1].legend(fontsize=8.0, frameon=True)

    att40 = attribution_df.loc[attribution_df["threshold_mw"] == 40].sort_values("count_hours", ascending=True)
    ya = np.arange(len(att40))
    axes[2].barh(ya, att40["share_pct"], color="#7c3aed", alpha=0.85)
    axes[2].set_yticks(ya)
    axes[2].set_yticklabels(att40["driver_bucket"], fontsize=8.0)
    axes[2].set_xlabel("Share of |Error| >= 40 MW Hours (%)")
    axes[2].set_title(f"Severe Error Attribution (|Err| >= 40 MW, n={int(att40['total_severe_hours'].iloc[0])})")
    axes[2].set_xlim(0, att40["share_pct"].max() * 1.28)
    for i, (sh, cnt) in enumerate(zip(att40["share_pct"], att40["count_hours"])):
        axes[2].text(sh + 0.6, i, f"{sh:.1f}% ({cnt})", va="center", fontsize=8.0)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase08_error_visualizations(
    obs_df: pd.DataFrame,
    full_24_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    worst_days_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    hm_hw_mae: pd.DataFrame,
    hm_hm_mae: pd.DataFrame,
    weekday_df: pd.DataFrame,
    holiday_df: pd.DataFrame,
    per_holiday_df: pd.DataFrame,
    month_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    weather_shock_df: pd.DataFrame,
    attribution_df: pd.DataFrame,
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate the dedicated Phase 08 error visualization directory."""
    del full_24_df, daily_df
    out_dir = Path(figures_dir) if figures_dir is not None else (REPORT_FIGURES_DIR / "error_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "01_residual_timeseries": plot_error_residual_timeseries(
            obs_df, worst_days_df, out_dir / "01_residual_timeseries.png"
        ),
        "02_actual_vs_predicted_demand": plot_error_actual_vs_predicted(
            obs_df, out_dir / "02_actual_vs_predicted_demand.png"
        ),
        "03_error_by_hour_heatmap": plot_error_by_hour_heatmap(
            horizon_df, hm_hw_mae, hm_hm_mae, out_dir / "03_error_by_hour_heatmap.png"
        ),
        "04_error_by_weekday_and_holidays": plot_error_weekday_and_holidays(
            weekday_df, holiday_df, per_holiday_df, out_dir / "04_error_by_weekday_and_holidays.png"
        ),
        "05_error_by_month_and_season": plot_error_month_and_regime(
            month_df, regime_df, out_dir / "05_error_by_month_and_season.png"
        ),
        "06_worst_forecast_days": plot_worst_forecast_days(
            obs_df, worst_days_df, out_dir / "06_worst_forecast_days.png"
        ),
        "07_error_distribution_and_drivers": plot_error_distribution_and_drivers(
            obs_df, weather_shock_df, attribution_df, out_dir / "07_error_distribution_and_drivers.png"
        ),
    }


def plot_final_leaderboard_and_generalization(
    leaderboard_df: pd.DataFrame, cv_vs_test_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot 2025 holdout leaderboard (top competitive models) and 2024 CV vs 2025 Test generalization."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Exclude 73 MW naive_persistence bar distortion from axis scale; annotate its MAE cleanly in title
    sub_lb = leaderboard_df.loc[leaderboard_df.index != "naive_persistence"].sort_values("MAE (MW)", ascending=False)
    naive_p = leaderboard_df.loc["naive_persistence", "MAE (MW)"] if "naive_persistence" in leaderboard_df.index else None

    y = np.arange(len(sub_lb))
    colors = [
        "#059669" if m == "tuned_gbr_trial24" else ("#2563eb" if ("gbr" in str(m) or "rf_" in str(m)) else "#94a3b8")
        for m in sub_lb.index
    ]
    axes[0].barh(y, sub_lb["MAE (MW)"], color=colors, alpha=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sub_lb.index, fontsize=8.5)
    axes[0].set_xlabel("2025 Unseen Holdout MAE (MW)")
    axes[0].set_xlim(0, sub_lb["MAE (MW)"].max() * 1.24)
    title_suffix = f" (naive_persistence={naive_p:.1f} MW)" if naive_p is not None else ""
    axes[0].set_title(f"2025 Holdout Leaderboard{title_suffix}", fontsize=10.2)
    for i, (mae_v, wape_v) in enumerate(zip(sub_lb["MAE (MW)"], sub_lb["WAPE (%)"])):
        axes[0].text(mae_v + 0.3, i, f"{mae_v:.3f} MW ({wape_v:.2f}%)", va="center", fontsize=7.8)

    # Panel 2: CV 2024 vs Test 2025 Generalization
    cv_ord = cv_vs_test_df.copy()
    x = np.arange(len(cv_ord))
    w = 0.36
    axes[1].bar(x - w / 2, cv_ord["CV_2024_MAE"], width=w, color="#93c5fd", label="2024 CV Out-of-Fold MAE")
    axes[1].bar(x + w / 2, cv_ord["Test_2025_MAE"], width=w, color="#1d4ed8", label="2025 Untouched Holdout MAE")
    short_names = [m.replace("hgbr_global_", "hgbr_").replace("_global_ratio", "_ratio").replace("tuned_gbr_trial24", "Tuned GBR\n(Trial #24)").replace("seasonal_naive_daytype", "Seasonal\nNaive").replace("hgbr_direct_multioutput_24d_ratio", "Direct 24D").replace("hgbr_per_horizon_24_ratio", "Per-Horizon 24") for m in cv_ord["model"]]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=22, ha="right", fontsize=8.0)
    axes[1].set_ylabel("MAE (MW)")
    axes[1].set_title("Generalization Stability: 2024 CV vs. 2025 Final Holdout")
    axes[1].set_ylim(0, max(cv_ord["CV_2024_MAE"].max(), cv_ord["Test_2025_MAE"].max()) * 1.2)
    axes[1].legend(fontsize=8.2, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_final_forecasts_and_peaks(
    obs_df: pd.DataFrame, horizon_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot 2025 summer/winter record peak forecast episodes and 24-hour horizon profile."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 6.8))

    # Top-left: Summer heatwave episode (Jun 10-21 2025)
    for ax, start_s, end_s, title_s in [
        (axes[0, 0], "2025-06-10 00:00", "2025-06-21 23:00", "2025 Summer Heat Peak Window (Jun 10–21, Max 651.5 MW)"),
        (axes[0, 1], "2025-12-20 00:00", "2025-12-31 23:00", "2025 Winter Record Peak Window (Dec 20–31, Max 675.0 MW)"),
    ]:
        sub = obs_df.loc[start_s:end_s]
        ax.plot(sub.index, sub["actual_mw"], color="#111827", lw=1.4, label="Actual 2025 MW")
        ax.plot(sub.index, sub["tuned_gbr_trial24"], color="#2563eb", lw=1.3, ls="--", label="Tuned GBR (Trial #24)")
        ax.plot(sub.index, sub["seasonal_naive_daytype"], color="#94a3b8", lw=0.9, ls=":", alpha=0.8, label="Seasonal Naive")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_title(title_s, fontsize=9.8)
        ax.set_ylabel("Demand (MW)")
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Bottom-left: Extrapolation vs Raw-MW HGBR on 2025 Hours Exceeding 2024 Train Peak (631.6 MW)
    train_max_approx = obs_df.loc[obs_df["actual_mw"] > 631.6]
    if not train_max_approx.empty:
        sub_hi = train_max_approx.sort_index()
        x_hi = np.arange(len(sub_hi))
        w = 0.28
        axes[1, 0].bar(x_hi - w, sub_hi["tuned_gbr_trial24"] - sub_hi["actual_mw"], width=w, color="#059669", label="Tuned Ratio GBR Error")
        axes[1, 0].bar(x_hi, sub_hi["hgbr_global_raw_mw"] - sub_hi["actual_mw"], width=w, color="#dc2626", label="Raw-MW HistGBR Error (Tree Ceiling)")
        axes[1, 0].bar(x_hi + w, sub_hi["seasonal_naive_daytype"] - sub_hi["actual_mw"], width=w, color="#94a3b8", label="Seasonal Naive Error")
        axes[1, 0].axhline(0.0, color="#111827", lw=0.9)
        axes[1, 0].set_title(f"2025 Record Hours > 631.6 MW Train Peak (n={len(sub_hi)}h)")
        axes[1, 0].set_xlabel("Chronological Peak-Exceedance Hour Index (2025)")
        axes[1, 0].set_ylabel("Prediction Bias = Pred - Actual (MW)")
        axes[1, 0].legend(fontsize=7.6, frameon=True)

    # Bottom-right: All 24 Horizons MAE / RMSE / |MBE|
    h = horizon_df["forecast_horizon_h"]
    axes[1, 1].plot(h, horizon_df["MAE (MW)"], color="#2563eb", marker="o", ms=4, lw=1.8, label="MAE (MW)")
    axes[1, 1].plot(h, horizon_df["RMSE (MW)"], color="#7c3aed", marker="s", ms=3.5, lw=1.4, ls="--", label="RMSE (MW)")
    axes[1, 1].plot(h, horizon_df["MBE (MW)"].abs(), color="#dc2626", lw=1.3, ls=":", label="|Bias MBE| (MW)")
    axes[1, 1].plot(h, horizon_df["Seasonal Naive MAE (MW)"], color="#64748b", lw=1.2, ls="-.", alpha=0.8, label="Seasonal Naive MAE")
    axes[1, 1].set_title("2025 Test Accuracy Across All 24 Forecast Horizons")
    axes[1, 1].set_xlabel("Forecast Horizon h (1=00:00 .. 24=23:00)")
    axes[1, 1].set_ylabel("Error (MW)")
    axes[1, 1].set_xticks([1, 4, 8, 12, 16, 19, 22, 24])
    axes[1, 1].legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_final_stability_and_bias(
    daily_2025_df: pd.DataFrame, month_df: pd.DataFrame, obs_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot 365-day daily MAE stability, monthly MAE/MBE/WAPE, and demand quantile bias."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    dmae = daily_2025_df["MAE (MW)"]
    axes[0].hist(dmae, bins=32, color="#2563eb", alpha=0.82, edgecolor="white")
    axes[0].axvline(dmae.median(), color="#111827", lw=1.5, ls="--", label=f"Median: {dmae.median():.2f} MW")
    axes[0].axvline(dmae.quantile(0.90), color="#d97706", lw=1.5, ls=":", label=f"P90: {dmae.quantile(0.90):.2f} MW")
    axes[0].axvline(15.0, color="#059669", lw=1.2, ls="-.", label=f"<=15 MW: {(dmae <= 15).mean()*100:.1f}% days")
    axes[0].set_title("2025 Daily Stability Across 365 Forecast Days")
    axes[0].set_xlabel("Daily 24h Forecast MAE (MW)")
    axes[0].set_ylabel("Number of 2025 Days")
    axes[0].legend(fontsize=7.8, frameon=True)

    xm = np.arange(len(month_df))
    w = 0.36
    axes[1].bar(xm - w / 2, month_df["MAE (MW)"], width=w, color="#2563eb", label="MAE (MW)")
    axes[1].bar(xm + w / 2, month_df["MBE (MW)"], width=w, color="#dc2626", alpha=0.85, label="Signed MBE (MW)")
    axes[1].axhline(0.0, color="#111827", lw=0.8)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], fontsize=8.5)
    axes[1].set_title("Monthly 2025 MAE & Forecast Bias (MBE)")
    axes[1].set_ylabel("MW")
    axes[1].legend(fontsize=8.0, frameon=True)

    # Panel 3: Error & MBE across actual demand deciles on 2025 test set
    q_bins = pd.qcut(obs_df["actual_mw"], q=10, duplicates="drop")
    dec_rows = []
    for i, (_, grp) in enumerate(obs_df.groupby(q_bins, observed=True), start=1):
        dec_rows.append(
            {
                "decile": f"D{i}",
                "mae": float(grp["abs_error_mw"].mean()),
                "mbe": float(grp["error_mw"].mean()),
            }
        )
    dec_df = pd.DataFrame(dec_rows)
    xd = np.arange(len(dec_df))
    axes[2].bar(xd - w / 2, dec_df["mae"], width=w, color="#0284c7", label="MAE (MW)")
    axes[2].bar(xd + w / 2, dec_df["mbe"], width=w, color="#dc2626", alpha=0.85, label="MBE (MW)")
    axes[2].axhline(0.0, color="#111827", lw=0.8)
    axes[2].set_xticks(xd)
    axes[2].set_xticklabels(dec_df["decile"], fontsize=8.5)
    axes[2].set_title("2025 Error & Bias by Demand Decile (D1=Lowest .. D10=Peak)")
    axes[2].set_ylabel("MW")
    axes[2].legend(fontsize=8.0, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_explainability_feature_importance(
    perm_periods_df: pd.DataFrame, group_perm_df: pd.DataFrame, out_path: Path
) -> str:
    """Plot Top 15 2025 out-of-sample MW permutation importances and grouped family reliance."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    top15 = perm_periods_df.head(15).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top15))
    axes[0].barh(
        y,
        top15["perm_mae_increase_mean_mw"],
        xerr=top15["perm_mae_increase_std_mw"],
        color="#2563eb",
        alpha=0.88,
        capsize=3,
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(top15["feature"], fontsize=8.3)
    axes[0].set_xlabel("2025 Holdout MAE Increase When Permuted (MW)")
    axes[0].set_title("Top 15 Features: MW Permutation Importance (2025 Test)")
    axes[0].set_xlim(0, top15["perm_mae_increase_mean_mw"].max() * 1.25)
    for i, (pv, ti) in enumerate(zip(top15["perm_mae_increase_mean_mw"], top15["tree_impurity_importance"])):
        axes[0].text(pv + 0.12, i, f"+{pv:.2f} MW (imp={ti:.3f})", va="center", fontsize=7.6)

    gp = group_perm_df.iloc[::-1].reset_index(drop=True)
    yg = np.arange(len(gp))
    axes[1].barh(yg, gp["group_perm_mae_increase_mw"], color="#7c3aed", alpha=0.88)
    axes[1].set_yticks(yg)
    axes[1].set_yticklabels(gp["feature_group"], fontsize=8.5)
    axes[1].set_xlabel("2025 Holdout MAE Increase Under Joint Group Permutation (MW)")
    axes[1].set_title("Correlated Feature-Group Reliance (Joint Ablation)")
    axes[1].set_xlim(0, gp["group_perm_mae_increase_mw"].max() * 1.22)
    for i, v in enumerate(gp["group_perm_mae_increase_mw"]):
        axes[1].text(v + 0.35, i, f"+{v:.2f} MW", va="center", fontsize=8.3)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_explainability_periods_and_interactions(
    perm_periods_df: pd.DataFrame, pdp_shape: Any, pdp_hour_temp: Any, out_path: Path
) -> str:
    """Plot feature importance across 2024/2025 seasons plus 2D partial dependence surfaces."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})

    # Heatmap of Top 10 feature permutation MW across 2024 CV + 2025 seasons
    top10 = perm_periods_df.head(10).copy()
    pcols = ["cv_2024_perm_mae_mw", "Winter_perm_mae_mw", "Summer_perm_mae_mw", "Monsoon_perm_mae_mw", "Post-monsoon_perm_mae_mw"]
    plabels = ["2024 CV", "Winter 25", "Summer 25", "Monsoon 25", "Post-Mon 25"]
    mat = top10[pcols].to_numpy(dtype="float64")
    im = axes[0].imshow(mat, aspect="auto", cmap="Blues")
    axes[0].set_xticks(np.arange(len(plabels)))
    axes[0].set_xticklabels(plabels, rotation=20, ha="right", fontsize=8.2)
    axes[0].set_yticks(np.arange(len(top10)))
    axes[0].set_yticklabels(top10["feature"], fontsize=8.0)
    axes[0].set_title("Feature Permutation Importance Across Periods (MW)")
    fig.colorbar(im, ax=axes[0], shrink=0.82, pad=0.03)

    # 2D Partial Dependence: rel_load_prev_day_same_hour x rel_load_latest_same_daytype
    g1, g2 = pdp_shape["grid_values"]
    z1 = pdp_shape["average"][0]
    c1 = axes[1].contourf(g2, g1, z1, levels=14, cmap="viridis")
    axes[1].set_title("2D PDP: Ratio Prediction Interaction\n(Prev Day vs. Same Daytype Ratio)")
    axes[1].set_xlabel("rel_load_latest_same_daytype")
    axes[1].set_ylabel("rel_load_prev_day_same_hour")
    fig.colorbar(c1, ax=axes[1], shrink=0.82, pad=0.03, label="Pred Ratio")

    # 2D Partial Dependence: hour x temp_at_issue_c
    gh, gt = pdp_hour_temp["grid_values"]
    z2 = pdp_hour_temp["average"][0]
    c2 = axes[2].contourf(gt, gh, z2, levels=14, cmap="magma")
    axes[2].set_title("2D PDP: Weak Pre-Issue Temp Effect\n(Hour of Day vs. Temp at Issue Time)")
    axes[2].set_xlabel("temp_at_issue_c (deg C)")
    axes[2].set_ylabel("Target Hour (0..23)")
    fig.colorbar(c2, ax=axes[2], shrink=0.82, pad=0.03, label="Pred Ratio")

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_phase09_final_visualizations(
    obs_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    cv_vs_test_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    month_df: pd.DataFrame,
    daily_2025_df: pd.DataFrame,
    perm_periods_df: pd.DataFrame,
    group_perm_df: pd.DataFrame,
    pdp_shape: Any,
    pdp_hour_temp: Any,
    figures_dir: Path | None = None,
) -> dict[str, str]:
    """Generate all Phase 09 final evaluation & explainability charts."""
    out_dir = Path(figures_dir) if figures_dir is not None else (REPORT_FIGURES_DIR / "final_evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "01_test_leaderboard_and_generalization": plot_final_leaderboard_and_generalization(
            leaderboard_df, cv_vs_test_df, out_dir / "01_test_leaderboard_and_generalization.png"
        ),
        "02_test_forecasts_and_peaks_2025": plot_final_forecasts_and_peaks(
            obs_df, horizon_df, out_dir / "02_test_forecasts_and_peaks_2025.png"
        ),
        "03_test_stability_and_bias": plot_final_stability_and_bias(
            daily_2025_df, month_df, obs_df, out_dir / "03_test_stability_and_bias.png"
        ),
        "04_explainability_feature_importance": plot_explainability_feature_importance(
            perm_periods_df, group_perm_df, out_dir / "04_explainability_feature_importance.png"
        ),
        "05_explainability_periods_and_interactions": plot_explainability_periods_and_interactions(
            perm_periods_df, pdp_shape, pdp_hour_temp, out_dir / "05_explainability_periods_and_interactions.png"
        ),
    }
