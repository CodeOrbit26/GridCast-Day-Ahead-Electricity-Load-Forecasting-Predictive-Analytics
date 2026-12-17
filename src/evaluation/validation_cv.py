"""Expanding-window time-series cross-validation runner (Phase 05)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.features.pipeline import TrainOnlyFeatureScaler
from src.features.registry import MODEL_FEATURE_NAMES
from src.config import (
    DEFAULT_ISSUE_HOUR,
    MARKET_ISSUE_HOUR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COL,
    resolve_output_dirs,
)
from src.evaluation.metrics import compute_regression_metrics
from src.utils.splitting import DEFAULT_CV_PERIODS_2024, DayAheadExpandingCV

CV_MODEL_COLS: tuple[str, ...] = (
    "seasonal_naive_daytype",
    "prev_day_same_hour",
    "prev_week_same_hour",
    "ridge_raw_mw",
    "ridge_ratio",
)


def load_engineered_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load Phase 04 leakage-safe engineered dataset."""
    source = Path(path) if path is not None else (PROCESSED_DATA_DIR / "engineered_features.parquet")
    if not source.exists():
        raise FileNotFoundError(
            f"Engineered features parquet not found at {source}. Run Phase 04 first."
        )
    df = pd.read_parquet(source)
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("Engineered dataset must have a timezone-aware DatetimeIndex.")
    return df


def _verify_rolling_day_ahead_origins(val_fold: pd.DataFrame, issue_hour: int) -> int:
    """Verify every validation day forms a complete 24h block with causal issue cutoff."""
    days = val_fold.index.normalize().unique().sort_values()
    for d in days:
        day_slice = val_fold.loc[val_fold.index.normalize() == d]
        if len(day_slice) != 24:
            raise ValueError(f"Validation day {d.date()} has {len(day_slice)} rows instead of 24.")
        if list(day_slice.index.hour) != list(range(24)):
            raise ValueError(f"Validation day {d.date()} does not span continuous hours 0..23.")
        issue_ts = (d - pd.Timedelta(days=1)) + pd.Timedelta(hours=issue_hour)
        if issue_ts >= day_slice.index.min():
            raise ValueError(f"Issue time {issue_ts} is not strictly before target day {d.date()}.")
    return int(len(days))


def run_phase05_cv(
    engineered_path: Path | None = None,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    ridge_alpha: float = 10.0,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run expanding-window day-ahead CV strictly inside the 2023-2024 training pool."""
    from src.utils.visualization import generate_phase05_figures

    eng_df = load_engineered_dataset(path=engineered_path)
    # Keep ONLY 2023-2024 training/CV pool; holdout 2025 remains untouched
    train_pool = eng_df.loc[eng_df["split"] == "train"].copy()
    test_holdout = eng_df.loc[eng_df["split"] == "test"]
    if train_pool.empty:
        raise ValueError("No training rows found in engineered dataset.")
    if not test_holdout.empty:
        assert train_pool.index.max() < test_holdout.index.min()

    cv = DayAheadExpandingCV(
        validation_periods=DEFAULT_CV_PERIODS_2024,
        issue_hour=issue_hour,
        min_train_days=180,
    )
    folds_df = cv.folds_to_frame(train_pool)

    # Also compute fold metadata under market auction cutoff (issue_hour=12) for audit comparison
    cv_market = DayAheadExpandingCV(
        validation_periods=DEFAULT_CV_PERIODS_2024,
        issue_hour=MARKET_ISSUE_HOUR,
        min_train_days=180,
    )
    folds_market_df = cv_market.folds_to_frame(train_pool)

    feature_cols = list(MODEL_FEATURE_NAMES)
    fold_metric_rows: list[dict[str, Any]] = []
    oof_chunks: list[pd.DataFrame] = []

    for fold_spec, (tr_pos, va_pos) in zip(cv.describe_folds(train_pool), cv.split(train_pool)):
        tr_fold = train_pool.iloc[tr_pos]
        va_fold = train_pool.iloc[va_pos]

        # Strict chronological and rolling-origin checks
        assert tr_fold.index.max() < va_fold.index.min()
        n_days = _verify_rolling_day_ahead_origins(va_fold, issue_hour=issue_hour)
        assert n_days == fold_spec.n_val_days

        # Fit preprocessing scaler & linear models strictly on observed training fold rows
        tr_obs = tr_fold.loc[tr_fold["is_observed"]]
        scaler = TrainOnlyFeatureScaler(feature_cols).fit(tr_obs[feature_cols])
        X_tr_scaled = scaler.transform(tr_obs[feature_cols])
        X_va_scaled = scaler.transform(va_fold[feature_cols])

        y_tr_mw = tr_obs[TARGET_COL].to_numpy(dtype="float64")
        y_tr_ratio = tr_obs["target_ratio_to_causal_level"].to_numpy(dtype="float64")

        ridge_raw = Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE)
        ridge_raw.fit(X_tr_scaled, y_tr_mw)

        ridge_rat = Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE)
        ridge_rat.fit(X_tr_scaled, y_tr_ratio)

        # Predict all 24h rows of every validation day in this fold
        fold_preds = pd.DataFrame(index=va_fold.index)
        fold_preds["fold_id"] = fold_spec.fold_id
        fold_preds["period_label"] = fold_spec.period_label
        fold_preds["actual_mw"] = va_fold[TARGET_COL].to_numpy(dtype="float64")
        fold_preds["is_observed"] = va_fold["is_observed"].to_numpy(dtype=bool)
        fold_preds["seasonal_naive_daytype"] = va_fold["load_latest_same_daytype_mw"].to_numpy(
            dtype="float64"
        )
        fold_preds["prev_day_same_hour"] = va_fold["load_prev_day_same_hour_mw"].to_numpy(
            dtype="float64"
        )
        fold_preds["prev_week_same_hour"] = va_fold["load_prev_week_same_hour_mw"].to_numpy(
            dtype="float64"
        )
        fold_preds["ridge_raw_mw"] = ridge_raw.predict(X_va_scaled)
        fold_preds["ridge_ratio"] = (
            ridge_rat.predict(X_va_scaled)
            * va_fold["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")
        )
        oof_chunks.append(fold_preds)

        # Evaluate strictly on observed validation rows of this fold
        va_eval = fold_preds.loc[fold_preds["is_observed"]]
        for model_name in CV_MODEL_COLS:
            metrics = compute_regression_metrics(va_eval["actual_mw"], va_eval[model_name])
            fold_metric_rows.append(
                {
                    "fold_id": fold_spec.fold_id,
                    "period_label": fold_spec.period_label,
                    "train_start": fold_spec.train_start,
                    "train_end": fold_spec.train_end,
                    "val_start": fold_spec.val_start,
                    "val_end": fold_spec.val_end,
                    "n_train_rows": fold_spec.n_train_rows,
                    "n_train_observed": fold_spec.n_train_observed,
                    "n_val_rows": fold_spec.n_val_rows,
                    "n_val_observed": fold_spec.n_val_observed,
                    "forecast_horizon_hours": fold_spec.forecast_horizon_hours,
                    "model": model_name,
                    **metrics,
                }
            )

    oof_df = pd.concat(oof_chunks, axis=0)
    fold_metrics_df = pd.DataFrame(fold_metric_rows)

    # Aggregate mean/std across folds and pooled out-of-fold metrics
    oof_obs = oof_df.loc[oof_df["is_observed"]]
    pooled_summary: dict[str, dict[str, Any]] = {}
    for model_name in CV_MODEL_COLS:
        pooled_m = compute_regression_metrics(oof_obs["actual_mw"], oof_obs[model_name])
        sub = fold_metrics_df[fold_metrics_df["model"] == model_name]
        pooled_summary[model_name] = {
            "pooled_oof_metrics": pooled_m,
            "mean_across_folds": {
                "MAE (MW)": round(float(sub["MAE (MW)"].mean()), 3),
                "RMSE (MW)": round(float(sub["RMSE (MW)"].mean()), 3),
                "MAPE (%)": round(float(sub["MAPE (%)"].mean()), 3),
                "WAPE (%)": round(float(sub["WAPE (%)"].mean()), 3),
                "sMAPE (%)": round(float(sub["sMAPE (%)"].mean()), 3),
                "MBE (MW)": round(float(sub["MBE (MW)"].mean()), 3),
            },
            "std_across_folds": {
                "MAE (MW)": round(float(sub["MAE (MW)"].std()), 3),
                "MAPE (%)": round(float(sub["MAPE (%)"].std()), 3),
            },
        }

    cv_summary = {
        "pipeline_phase": "Phase 05 — Time-Series Cross-Validation",
        "splitter": "DayAheadExpandingCV (calendar-day aligned, issue-time cutoff guarded)",
        "issue_hour": int(issue_hour),
        "n_folds": int(cv.get_n_splits()),
        "train_pool_range": [train_pool.index.min().isoformat(), train_pool.index.max().isoformat()],
        "total_oof_rows": int(len(oof_df)),
        "total_oof_observed_rows": int(len(oof_obs)),
        "holdout_2025_untouched": True,
        "folds_metadata": folds_df.to_dict(orient="records"),
        "market_cutoff_12h_gap_check": folds_market_df[
            ["fold_id", "train_end", "first_issue_ts", "val_start", "gap_hours"]
        ].to_dict(orient="records"),
        "model_cv_summary": pooled_summary,
    }

    output_paths: dict[str, str] = {}
    figure_paths: dict[str, str] = {}
    if write_outputs:
        dirs = resolve_output_dirs(artifacts_dir=artifacts_dir, figures_dir=figures_dir)
        fig_dir = dirs["figures"]
        proc_dir = dirs["processed"]
        rep_dir = dirs["experiments"]
        for d in (proc_dir, rep_dir, fig_dir):
            d.mkdir(parents=True, exist_ok=True)

        oof_parquet = proc_dir / "phase05_cv_predictions_2024.parquet"
        oof_df.to_parquet(oof_parquet)
        output_paths["cv_predictions_parquet"] = str(oof_parquet)

        folds_csv = rep_dir / "phase05_cv_folds_metadata.csv"
        folds_df.to_csv(folds_csv, index=False)
        output_paths["cv_folds_csv"] = str(folds_csv)

        metrics_csv = rep_dir / "phase05_cv_fold_metrics.csv"
        fold_metrics_df.to_csv(metrics_csv, index=False)
        output_paths["cv_fold_metrics_csv"] = str(metrics_csv)

        summary_json = rep_dir / "phase05_cv_summary.json"
        summary_json.write_text(json.dumps(cv_summary, indent=2) + "\n", encoding="utf-8")
        output_paths["cv_summary_json"] = str(summary_json)

        figure_paths = generate_phase05_figures(
            eng_df=eng_df,
            folds_df=folds_df,
            fold_metrics_df=fold_metrics_df,
            figures_dir=fig_dir,
        )

    return {
        "folds_df": folds_df,
        "folds_market_df": folds_market_df,
        "fold_metrics_df": fold_metrics_df,
        "oof_df": oof_df,
        "cv_summary": cv_summary,
        "output_paths": output_paths,
        "figure_paths": figure_paths,
    }
