"""Phase 06 gradient boosting CV training, timing, artifact export, and experiment tracking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ISSUE_HOUR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COL,
    resolve_output_dirs,
)
from src.evaluation.metrics import (
    build_experiment_comparison_table,
    compute_hourly_error_breakdown,
    compute_regression_metrics,
)
from src.models.estimators import (
    CANDIDATE_MODEL_SPECS,
    DailyMultiOutputForecaster,
    ModelSpec,
    build_estimator_from_spec,
    get_algorithm_compatibility_summary,
    get_hourly_feature_cols,
    reconstruct_mw_prediction,
    target_column_for_mode,
)
from src.utils.splitting import DEFAULT_CV_PERIODS_2024, DayAheadExpandingCV
from src.evaluation.validation_cv import load_engineered_dataset


def _fit_and_predict_spec(
    spec: ModelSpec,
    tr_obs_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[Any, np.ndarray, float]:
    """Fit one candidate spec strictly on ``tr_obs_df`` and predict on ``eval_df``."""
    estimator = build_estimator_from_spec(spec)
    target_col = target_column_for_mode(spec.target_mode)
    causal_level = eval_df["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")

    t0 = time.perf_counter()
    if isinstance(estimator, DailyMultiOutputForecaster):
        estimator.fit(tr_obs_df, target_col=target_col)
        fit_secs = time.perf_counter() - t0
        raw_pred = estimator.predict_hourly(eval_df)
    else:
        y_tr = tr_obs_df[target_col].to_numpy(dtype="float64")
        estimator.fit(tr_obs_df[feature_cols], y_tr)
        fit_secs = time.perf_counter() - t0
        raw_pred = estimator.predict(eval_df[feature_cols])

    pred_mw = reconstruct_mw_prediction(
        raw_pred=raw_pred,
        target_mode=spec.target_mode,
        causal_level_mw=causal_level,
    )
    return estimator, pred_mw, float(fit_secs)


def fit_spec_on_full_train_pool(
    spec: ModelSpec,
    train_pool_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[Any, float]:
    """Fit a final model artifact strictly on observed 2023-2024 training pool rows."""
    cols = feature_cols or get_hourly_feature_cols()
    tr_obs = train_pool_df.loc[train_pool_df["is_observed"]].copy()
    estimator = build_estimator_from_spec(spec)
    target_col = target_column_for_mode(spec.target_mode)

    t0 = time.perf_counter()
    if isinstance(estimator, DailyMultiOutputForecaster):
        estimator.fit(tr_obs, target_col=target_col)
    else:
        estimator.fit(tr_obs[cols], tr_obs[target_col].to_numpy(dtype="float64"))
    fit_secs = time.perf_counter() - t0
    return estimator, float(fit_secs)


def run_phase06_gbdt_cv(
    engineered_path: Path | None = None,
    phase05_oof_path: Path | None = None,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
    specs: tuple[ModelSpec, ...] = CANDIDATE_MODEL_SPECS,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Evaluate GBDT architectures and multi-horizon strategies on 2024 expanding CV.

    The 2025 holdout test split remains completely untouched throughout Phase 06.
    """
    from src.utils.visualization import generate_phase06_figures

    eng_df = load_engineered_dataset(path=engineered_path)
    train_pool = eng_df.loc[eng_df["split"] == "train"].copy()
    test_holdout = eng_df.loc[eng_df["split"] == "test"]
    if train_pool.empty:
        raise ValueError("Training pool is empty.")
    if not test_holdout.empty:
        assert train_pool.index.max() < test_holdout.index.min()

    cv = DayAheadExpandingCV(
        validation_periods=DEFAULT_CV_PERIODS_2024,
        issue_hour=issue_hour,
        min_train_days=180,
    )
    feature_cols = get_hourly_feature_cols()
    fold_specs = cv.describe_folds(train_pool)
    fold_splits = list(cv.split(train_pool))

    # Build base OOF table anchored on Phase 05 validation index + baseline references
    oof_chunks: list[pd.DataFrame] = []
    for fspec, (_, va_pos) in zip(fold_specs, fold_splits):
        va_fold = train_pool.iloc[va_pos]
        chunk = pd.DataFrame(index=va_fold.index)
        chunk["fold_id"] = fspec.fold_id
        chunk["period_label"] = fspec.period_label
        chunk["actual_mw"] = va_fold[TARGET_COL].to_numpy(dtype="float64")
        chunk["is_observed"] = va_fold["is_observed"].to_numpy(dtype=bool)
        chunk["seasonal_naive_daytype"] = va_fold["load_latest_same_daytype_mw"].to_numpy(
            dtype="float64"
        )
        chunk["prev_day_same_hour"] = va_fold["load_prev_day_same_hour_mw"].to_numpy(
            dtype="float64"
        )
        chunk["prev_week_same_hour"] = va_fold["load_prev_week_same_hour_mw"].to_numpy(
            dtype="float64"
        )
        oof_chunks.append(chunk)

    oof_df = pd.concat(oof_chunks, axis=0)

    # Merge Phase 05 Ridge OOF benchmarks if available on disk for unified comparison
    p5_path = (
        Path(phase05_oof_path)
        if phase05_oof_path is not None
        else (PROCESSED_DATA_DIR / "phase05_cv_predictions_2024.parquet")
    )
    reference_models = ["seasonal_naive_daytype", "prev_day_same_hour", "prev_week_same_hour"]
    if p5_path.exists():
        p5_df = pd.read_parquet(p5_path)
        for col in ("ridge_raw_mw", "ridge_ratio"):
            if col in p5_df.columns and p5_df.index.equals(oof_df.index):
                oof_df[col] = p5_df[col].to_numpy(dtype="float64")
                reference_models.append(col)

    fold_metric_rows: list[dict[str, Any]] = []
    experiment_rows: list[dict[str, Any]] = []
    saved_model_paths: dict[str, str] = {}

    dirs = resolve_output_dirs(artifacts_dir=artifacts_dir, figures_dir=figures_dir)
    models_dir = dirs["models"]
    if write_outputs:
        models_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        cv_fit_total_s = 0.0
        spec_oof_preds: list[np.ndarray] = []

        for fspec, (tr_pos, va_pos) in zip(fold_specs, fold_splits):
            tr_fold = train_pool.iloc[tr_pos]
            va_fold = train_pool.iloc[va_pos]
            assert tr_fold.index.max() < va_fold.index.min()

            tr_obs = tr_fold.loc[tr_fold["is_observed"]].copy()
            _, va_pred_mw, fit_s = _fit_and_predict_spec(
                spec=spec,
                tr_obs_df=tr_obs,
                eval_df=va_fold,
                feature_cols=feature_cols,
            )
            cv_fit_total_s += fit_s
            spec_oof_preds.append(va_pred_mw)

            va_obs_mask = va_fold["is_observed"].to_numpy(dtype=bool)
            fold_m = compute_regression_metrics(
                va_fold.loc[va_obs_mask, TARGET_COL].to_numpy(dtype="float64"),
                va_pred_mw[va_obs_mask],
            )
            fold_metric_rows.append(
                {
                    "fold_id": fspec.fold_id,
                    "period_label": fspec.period_label,
                    "model_id": spec.model_id,
                    "algorithm_family": spec.algorithm_family,
                    "strategy": spec.strategy,
                    "target_mode": spec.target_mode,
                    "fit_seconds": round(fit_s, 3),
                    **fold_m,
                }
            )

        oof_df[spec.model_id] = np.concatenate(spec_oof_preds)

        # Fit final Phase 06 artifact on the 2023-2024 training pool only
        full_estimator, full_fit_s = fit_spec_on_full_train_pool(
            spec=spec, train_pool_df=train_pool, feature_cols=feature_cols
        )
        if write_outputs:
            model_file = models_dir / f"phase06_{spec.model_id}.joblib"
            joblib.dump(
                {
                    "estimator": full_estimator,
                    "spec": spec,
                    "feature_cols": feature_cols,
                    "train_pool_start": train_pool.index.min().isoformat(),
                    "train_pool_end": train_pool.index.max().isoformat(),
                    "random_state": RANDOM_STATE,
                },
                model_file,
            )
            saved_model_paths[spec.model_id] = str(model_file)

        oof_obs = oof_df.loc[oof_df["is_observed"]]
        oof_m = compute_regression_metrics(oof_obs["actual_mw"], oof_obs[spec.model_id])
        baseline_m = compute_regression_metrics(
            oof_obs["actual_mw"], oof_obs["seasonal_naive_daytype"]
        )
        sub_folds = [r for r in fold_metric_rows if r["model_id"] == spec.model_id]
        fold_maes = [r["MAE (MW)"] for r in sub_folds]

        experiment_rows.append(
            {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "algorithm_family": spec.algorithm_family,
                "strategy": spec.strategy,
                "target_mode": spec.target_mode,
                "random_state": RANDOM_STATE,
                "params_json": json.dumps(spec.params, sort_keys=True),
                "cv_total_fit_seconds": round(cv_fit_total_s, 3),
                "cv_mean_fold_fit_seconds": round(cv_fit_total_s / len(fold_splits), 3),
                "full_train_fit_seconds": round(full_fit_s, 3),
                "fold_mae_mean_mw": round(float(np.mean(fold_maes)), 3),
                "fold_mae_std_mw": round(float(np.std(fold_maes, ddof=1)), 3),
                "delta_mae_vs_seasonal_naive_mw": round(
                    oof_m["MAE (MW)"] - baseline_m["MAE (MW)"], 3
                ),
                "mae_gain_vs_seasonal_naive_pct": round(
                    (1.0 - oof_m["MAE (MW)"] / baseline_m["MAE (MW)"]) * 100.0, 2
                ),
                **oof_m,
            }
        )

    # Also record fold metrics for baseline references for unified fold plotting
    for ref_col in reference_models:
        for fspec, (_, va_pos) in zip(fold_specs, fold_splits):
            sub_va = oof_df.loc[oof_df["fold_id"] == fspec.fold_id]
            sub_obs = sub_va.loc[sub_va["is_observed"]]
            m = compute_regression_metrics(sub_obs["actual_mw"], sub_obs[ref_col])
            fold_metric_rows.append(
                {
                    "fold_id": fspec.fold_id,
                    "period_label": fspec.period_label,
                    "model_id": ref_col,
                    "algorithm_family": "Reference",
                    "strategy": "reference",
                    "target_mode": "raw_mw",
                    "fit_seconds": 0.0,
                    **m,
                }
            )

    all_model_cols = reference_models + [s.model_id for s in specs]
    comparison_table = build_experiment_comparison_table(
        df_preds=oof_df,
        model_cols=all_model_cols,
        reference_model="seasonal_naive_daytype",
        actual_col="actual_mw",
        observed_mask_col="is_observed",
    )
    experiments_df = pd.DataFrame(experiment_rows).sort_values("MAE (MW)", ascending=True)
    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    hourly_metrics_df = compute_hourly_error_breakdown(
        df_preds=oof_df,
        model_cols=all_model_cols,
        actual_col="actual_mw",
        observed_mask_col="is_observed",
    )

    best_gbdt_id = str(experiments_df.iloc[0]["model_id"])
    summary_payload = {
        "pipeline_phase": "Phase 06 — Gradient Boosting Models (CV Only)",
        "holdout_2025_untouched": True,
        "train_pool_range": [train_pool.index.min().isoformat(), train_pool.index.max().isoformat()],
        "cv_evaluated_observed_hours": int(oof_df["is_observed"].sum()),
        "n_folds": len(fold_splits),
        "best_gbdt_model": best_gbdt_id,
        "best_gbdt_metrics": comparison_table.loc[best_gbdt_id].to_dict(),
        "best_baseline_metrics": comparison_table.loc["seasonal_naive_daytype"].to_dict(),
        "algorithm_compatibility": get_algorithm_compatibility_summary(),
        "leaderboard": comparison_table.to_dict(orient="index"),
    }

    output_paths: dict[str, str] = dict(saved_model_paths)
    figure_paths: dict[str, str] = {}
    if write_outputs:
        fig_dir = dirs["figures"]
        proc_dir = dirs["processed"]
        rep_dir = dirs["experiments"]
        for d in (proc_dir, rep_dir, fig_dir):
            d.mkdir(parents=True, exist_ok=True)

        oof_parquet = proc_dir / "phase06_cv_predictions_2024.parquet"
        oof_df.to_parquet(oof_parquet)
        output_paths["cv_predictions_parquet"] = str(oof_parquet)

        exp_csv = rep_dir / "phase06_experiments.csv"
        experiments_df.to_csv(exp_csv, index=False)
        output_paths["experiments_csv"] = str(exp_csv)

        comp_csv = rep_dir / "phase06_cv_comparison.csv"
        comparison_table.to_csv(comp_csv)
        output_paths["cv_comparison_csv"] = str(comp_csv)

        fold_csv = rep_dir / "phase06_cv_fold_metrics.csv"
        fold_metrics_df.to_csv(fold_csv, index=False)
        output_paths["cv_fold_metrics_csv"] = str(fold_csv)

        hourly_csv = rep_dir / "phase06_cv_hourly_metrics.csv"
        hourly_metrics_df.to_csv(hourly_csv, index=False)
        output_paths["cv_hourly_metrics_csv"] = str(hourly_csv)

        summary_json = rep_dir / "phase06_summary.json"
        summary_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        output_paths["summary_json"] = str(summary_json)

        figure_paths = generate_phase06_figures(
            oof_df=oof_df,
            comparison_table=comparison_table,
            experiments_df=experiments_df,
            fold_metrics_df=fold_metrics_df,
            hourly_metrics_df=hourly_metrics_df,
            best_gbdt_id=best_gbdt_id,
            figures_dir=fig_dir,
        )

    return {
        "oof_df": oof_df,
        "comparison_table": comparison_table,
        "experiments_df": experiments_df,
        "fold_metrics_df": fold_metrics_df,
        "hourly_metrics_df": hourly_metrics_df,
        "summary_payload": summary_payload,
        "output_paths": output_paths,
        "figure_paths": figure_paths,
    }
