"""Leakage-safe feature engineering pipeline, training-only scaler, and correlation analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features.calendar import build_calendar_and_cyclical_features
from src.features.historical_load import build_historical_load_features
from src.features.registry import (
    BLOCKED_FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    build_availability_matrix_list,
)
from src.features.weather import build_pre_issue_weather_features
from src.config import (
    CLEAN_DEMAND_PARQUET_PATH,
    DEFAULT_ISSUE_HOUR,
    TARGET_COL,
    TEST_START,
    TRAIN_END,
    resolve_output_dirs,
)
from src.data.eda import load_validated_demand

NON_SCALED_BINARY_OR_CODE_COLS: tuple[str, ...] = (
    "is_weekend",
    "is_holiday",
    "prev_day_is_holiday",
    "next_day_is_holiday",
    "is_season_winter",
    "is_season_summer",
    "is_season_monsoon",
    "is_season_post_monsoon",
    "season_code",
)


def extract_holiday_dates(df: pd.DataFrame) -> set[object]:
    """Extract deterministic calendar dates marked as holidays."""
    if "is_holiday" not in df.columns:
        return set()
    return set(df.index[df["is_holiday"] == 1].date)


def build_day_ahead_features(
    history_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    holiday_dates: set[object],
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    enforce_single_origin_cutoff: bool = False,
) -> pd.DataFrame:
    """Construct the complete day-ahead feature matrix for ``target_index``.

    When ``enforce_single_origin_cutoff=True`` (used during operational forecasting
    and strict origin-by-origin verification), verifies that ``history_df`` contains
    zero timestamps beyond the earliest forecast issue origin.
    """
    if enforce_single_origin_cutoff:
        min_target_day = target_index.min().normalize()
        issue_ts = (min_target_day - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
        if history_df.index.max() > issue_ts:
            raise ValueError(
                f"Leakage detected: history_df max ({history_df.index.max()}) > issue_ts ({issue_ts})."
            )

    cal = build_calendar_and_cyclical_features(
        target_index=target_index,
        holiday_dates=holiday_dates,
        issue_hour=issue_hour,
    )
    load_feats = build_historical_load_features(
        history_df=history_df,
        target_index=target_index,
        target_is_holiday=cal["is_holiday"],
        issue_hour=issue_hour,
    )
    weather_feats = build_pre_issue_weather_features(
        history_df=history_df,
        target_index=target_index,
        issue_hour=issue_hour,
    )

    X = pd.concat([cal, load_feats, weather_feats], axis=1)
    X = X[list(MODEL_FEATURE_NAMES)]

    forbidden_present = [c for c in BLOCKED_FEATURE_NAMES if c in X.columns]
    assert not forbidden_present, f"Forbidden leakage columns present: {forbidden_present}"
    return X


class TrainOnlyFeatureScaler:
    """Fits StandardScaler exclusively on training data continuous features."""

    def __init__(self, feature_cols: list[str] | tuple[str, ...] = MODEL_FEATURE_NAMES) -> None:
        self.feature_cols = list(feature_cols)
        self.continuous_cols = [
            c for c in self.feature_cols if c not in NON_SCALED_BINARY_OR_CODE_COLS
        ]
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame) -> "TrainOnlyFeatureScaler":
        if X_train.empty:
            raise ValueError("Cannot fit scaler on empty training features.")
        self.scaler.fit(X_train[self.continuous_cols])
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("TrainOnlyFeatureScaler must be fitted on training data first.")
        out = X[self.feature_cols].copy()
        scaled_vals = self.scaler.transform(out[self.continuous_cols])
        out[self.continuous_cols] = scaled_vals
        return out

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)


def build_engineered_dataset(
    df: pd.DataFrame,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    train_end: str = TRAIN_END,
    test_start: str = TEST_START,
    drop_warmup: bool = True,
) -> pd.DataFrame:
    """Build full leakage-free engineered dataset with split labels and targets."""
    holiday_dates = extract_holiday_dates(df)
    X = build_day_ahead_features(
        history_df=df,
        target_index=df.index,
        holiday_dates=holiday_dates,
        issue_hour=issue_hour,
        enforce_single_origin_cutoff=False,
    )

    tz_name = str(df.index.tz)
    tr_end_ts = pd.Timestamp(train_end, tz=tz_name)
    te_start_ts = pd.Timestamp(test_start, tz=tz_name)

    engineered = X.copy()
    engineered[TARGET_COL] = df[TARGET_COL].to_numpy(dtype="float64")
    engineered["demand_mw_raw"] = df["demand_mw_raw"].to_numpy(dtype="float64")
    engineered["is_demand_imputed"] = df["is_demand_imputed"].to_numpy(dtype=bool)
    engineered["is_observed"] = ~engineered["is_demand_imputed"]
    engineered["target_ratio_to_causal_level"] = (
        engineered[TARGET_COL] / engineered["load_issue_roll24_mean_mw"]
    )
    engineered["split"] = np.where(
        engineered.index <= tr_end_ts,
        "train",
        np.where(engineered.index >= te_start_ts, "test", "gap"),
    )

    if drop_warmup:
        valid_mask = X.notna().all(axis=1)
        engineered = engineered.loc[valid_mask].copy()
        assert engineered[list(MODEL_FEATURE_NAMES)].notna().all().all()

    return engineered


def analyze_feature_correlations(
    engineered_df: pd.DataFrame,
    feature_cols: tuple[str, ...] = MODEL_FEATURE_NAMES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute feature-target and inter-feature correlations strictly on training rows."""
    train_obs = engineered_df.loc[
        (engineered_df["split"] == "train") & (engineered_df["is_observed"])
    ]
    if train_obs.empty:
        raise ValueError("No observed training rows available for correlation analysis.")

    X_tr = train_obs[list(feature_cols)]
    y_mw = train_obs[TARGET_COL]
    y_ratio = train_obs["target_ratio_to_causal_level"]

    records = []
    for col in feature_cols:
        s = X_tr[col]
        records.append(
            {
                "feature": col,
                "pearson_demand_mw": round(float(s.corr(y_mw, method="pearson")), 4),
                "spearman_demand_mw": round(float(s.corr(y_mw, method="spearman")), 4),
                "pearson_target_ratio": round(float(s.corr(y_ratio, method="pearson")), 4),
                "spearman_target_ratio": round(float(s.corr(y_ratio, method="spearman")), 4),
            }
        )
    corr_df = pd.DataFrame(records).sort_values(
        by="pearson_demand_mw", key=lambda c: c.abs(), ascending=False
    )

    # Identify highly collinear feature pairs (|r| >= 0.90) on training data
    feat_corr = X_tr.corr(method="pearson").abs()
    high_pairs: list[dict[str, Any]] = []
    cols_list = list(feature_cols)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            val = float(feat_corr.iloc[i, j])
            if val >= 0.90:
                high_pairs.append(
                    {
                        "feature_a": cols_list[i],
                        "feature_b": cols_list[j],
                        "abs_pearson_r": round(val, 4),
                    }
                )
    high_pairs.sort(key=lambda d: d["abs_pearson_r"], reverse=True)

    summary = {
        "analyzed_partition": "train_observed_only (<= 2024-12-31)",
        "train_observed_rows": int(len(train_obs)),
        "feature_count": int(len(feature_cols)),
        "top_10_by_abs_corr_demand_mw": corr_df.head(10).to_dict(orient="records"),
        "top_10_by_abs_corr_target_ratio": corr_df.sort_values(
            by="pearson_target_ratio", key=lambda c: c.abs(), ascending=False
        )
        .head(10)
        .to_dict(orient="records"),
        "collinear_pairs_ge_0_90_count": int(len(high_pairs)),
        "collinear_pairs_ge_0_90": high_pairs[:20],
    }
    return corr_df, summary


def run_phase04_feature_engineering(
    clean_path: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_md_dir: Path | None = None,
    figures_dir: Path | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run full Phase 04 feature engineering, scaling, correlation analysis, and exports."""
    from src.utils.visualization import plot_feature_correlations

    df = load_validated_demand(path=clean_path or CLEAN_DEMAND_PARQUET_PATH)
    engineered = build_engineered_dataset(df, issue_hour=issue_hour, drop_warmup=True)

    train_df = engineered.loc[engineered["split"] == "train"]
    test_df = engineered.loc[engineered["split"] == "test"]
    assert not train_df.empty and not test_df.empty
    assert train_df.index.max() < test_df.index.min()

    # Fit scaler strictly on training split
    scaler = TrainOnlyFeatureScaler(MODEL_FEATURE_NAMES)
    scaler.fit(train_df[list(MODEL_FEATURE_NAMES)])
    X_train_scaled = scaler.transform(train_df[list(MODEL_FEATURE_NAMES)])
    X_test_scaled = scaler.transform(test_df[list(MODEL_FEATURE_NAMES)])

    corr_df, corr_summary = analyze_feature_correlations(engineered)
    avail_matrix_df = pd.DataFrame(build_availability_matrix_list())

    summary_payload = {
        "pipeline_phase": "Phase 04 — Feature Engineering",
        "issue_hour": int(issue_hour),
        "raw_clean_rows": int(len(df)),
        "engineered_rows_after_warmup": int(len(engineered)),
        "warmup_rows_dropped": int(len(df) - len(engineered)),
        "warmup_end_dropped_before": engineered.index.min().isoformat(),
        "train_rows": int(len(train_df)),
        "train_observed_rows": int(train_df["is_observed"].sum()),
        "train_range": [train_df.index.min().isoformat(), train_df.index.max().isoformat()],
        "test_rows": int(len(test_df)),
        "test_observed_rows": int(test_df["is_observed"].sum()),
        "test_range": [test_df.index.min().isoformat(), test_df.index.max().isoformat()],
        "model_feature_count": int(len(MODEL_FEATURE_NAMES)),
        "blocked_feature_count": int(len(BLOCKED_FEATURE_NAMES)),
        "feature_families": engineered[list(MODEL_FEATURE_NAMES)].columns.tolist(),
        "nan_count_in_features": int(engineered[list(MODEL_FEATURE_NAMES)].isna().sum().sum()),
        "scaler_continuous_feature_count": int(len(scaler.continuous_cols)),
    }

    output_paths: dict[str, str] = {}
    if write_outputs:
        dirs = resolve_output_dirs(
            artifacts_dir=artifacts_dir,
            figures_dir=figures_dir,
            md_reports_dir=reports_md_dir,
        )
        proc_dir = dirs["processed"]
        rep_dir = dirs["experiments"]
        mod_dir = dirs["models"]
        md_dir = dirs["md_reports"]
        fig_dir = dirs["figures"]
        for d in (proc_dir, rep_dir, mod_dir, md_dir, fig_dir):
            d.mkdir(parents=True, exist_ok=True)

        eng_parquet = proc_dir / "engineered_features.parquet"
        eng_csv = proc_dir / "engineered_features.csv"
        engineered.to_parquet(eng_parquet)
        engineered.to_csv(eng_csv)
        output_paths["engineered_parquet"] = str(eng_parquet)
        output_paths["engineered_csv"] = str(eng_csv)

        scaler_path = mod_dir / "phase04_train_scaler.joblib"
        joblib.dump(scaler, scaler_path)
        output_paths["train_scaler_joblib"] = str(scaler_path)

        avail_csv = md_dir / "feature_availability_matrix.csv"
        avail_matrix_df.to_csv(avail_csv, index=False)
        output_paths["availability_matrix_csv"] = str(avail_csv)

        corr_csv = rep_dir / "phase04_feature_correlations.csv"
        corr_df.to_csv(corr_csv, index=False)
        output_paths["correlations_csv"] = str(corr_csv)

        corr_json = rep_dir / "phase04_feature_correlation_summary.json"
        corr_json.write_text(json.dumps(corr_summary, indent=2) + "\n", encoding="utf-8")
        output_paths["correlation_summary_json"] = str(corr_json)

        eng_json = rep_dir / "phase04_feature_engineering_summary.json"
        eng_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        output_paths["engineering_summary_json"] = str(eng_json)

        fig_path = plot_feature_correlations(corr_df, fig_dir / "15_feature_correlations.png")
        output_paths["feature_correlations_fig"] = fig_path

    return {
        "engineered_df": engineered,
        "scaler": scaler,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "correlations_df": corr_df,
        "correlation_summary": corr_summary,
        "availability_matrix_df": avail_matrix_df,
        "summary_payload": summary_payload,
        "output_paths": output_paths,
    }
