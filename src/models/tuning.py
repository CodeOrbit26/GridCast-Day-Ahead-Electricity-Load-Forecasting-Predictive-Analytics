"""Hyperparameter optimization over DayAheadExpandingCV (Phase 07)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import ParameterSampler

from src.config import (
    DEFAULT_ISSUE_HOUR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COL,
    resolve_output_dirs,
)
from src.evaluation.metrics import compute_regression_metrics
from src.models.estimators import CANDIDATE_MODEL_SPECS, get_hourly_feature_cols
from src.utils.splitting import DEFAULT_CV_PERIODS_2024, DayAheadExpandingCV
from src.evaluation.validation_cv import load_engineered_dataset

HGBR_SEARCH_SPACE: dict[str, list[Any]] = {
    "loss": ["squared_error", "absolute_error"],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.12],
    "max_iter": [150, 250, 400, 600, 800],
    "max_depth": [None, 4, 6, 8, 10],
    "max_leaf_nodes": [15, 23, 31, 47, 63],
    "min_samples_leaf": [10, 20, 35, 50, 80],
    "l2_regularization": [0.0, 0.05, 0.1, 0.5, 1.0, 5.0],
    "max_features": [0.6, 0.75, 0.9, 1.0],
    "early_stopping": [False],
}

GBR_SEARCH_SPACE: dict[str, list[Any]] = {
    "loss": ["squared_error"],
    "n_estimators": [120, 200, 300],
    "learning_rate": [0.03, 0.05, 0.08],
    "max_depth": [3, 4, 5],
    "min_samples_leaf": [15, 25, 40],
    "subsample": [0.7, 0.85, 1.0],
    "max_features": [0.5, 0.75, 1.0],
}


def _evaluate_params_on_cv(
    estimator_cls: type[HistGradientBoostingRegressor] | type[GradientBoostingRegressor],
    params: dict[str, Any],
    train_pool: pd.DataFrame,
    fold_specs: list[Any],
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
    feature_cols: list[str],
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate a single hyperparameter configuration over DayAheadExpandingCV in MW units."""
    full_params = {**params, "random_state": RANDOM_STATE}
    total_fit_s = 0.0
    oof_chunks: list[pd.DataFrame] = []
    per_fold_rows: list[dict[str, Any]] = []

    for fspec, (tr_pos, va_pos) in zip(fold_specs, fold_splits):
        tr_fold = train_pool.iloc[tr_pos]
        va_fold = train_pool.iloc[va_pos]
        assert tr_fold.index.max() < va_fold.index.min()

        tr_obs = tr_fold.loc[tr_fold["is_observed"]]
        X_tr = tr_obs[feature_cols]
        y_tr_ratio = tr_obs["target_ratio_to_causal_level"].to_numpy(dtype="float64")

        est = estimator_cls(**full_params)
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr_ratio)
        fit_s = time.perf_counter() - t0
        total_fit_s += fit_s

        pred_ratio = est.predict(va_fold[feature_cols])
        pred_mw = pred_ratio * va_fold["load_issue_roll24_mean_mw"].to_numpy(dtype="float64")

        chunk = pd.DataFrame(
            {
                "fold_id": fspec.fold_id,
                "period_label": fspec.period_label,
                "actual_mw": va_fold[TARGET_COL].to_numpy(dtype="float64"),
                "is_observed": va_fold["is_observed"].to_numpy(dtype=bool),
                "pred_mw": pred_mw,
            },
            index=va_fold.index,
        )
        oof_chunks.append(chunk)

        va_obs = chunk.loc[chunk["is_observed"]]
        fm = compute_regression_metrics(va_obs["actual_mw"], va_obs["pred_mw"])
        per_fold_rows.append(
            {
                "fold_id": fspec.fold_id,
                "period_label": fspec.period_label,
                "fit_seconds": round(fit_s, 3),
                **fm,
            }
        )

    oof_df = pd.concat(oof_chunks, axis=0)
    oof_obs = oof_df.loc[oof_df["is_observed"]]
    pooled_m = compute_regression_metrics(oof_obs["actual_mw"], oof_obs["pred_mw"])
    fold_maes = [r["MAE (MW)"] for r in per_fold_rows]

    metrics_summary = {
        "cv_total_fit_seconds": round(total_fit_s, 3),
        "cv_mean_fold_fit_seconds": round(total_fit_s / len(fold_splits), 3),
        "fold_mae_mean_mw": round(float(np.mean(fold_maes)), 3),
        "fold_mae_std_mw": round(float(np.std(fold_maes, ddof=1)), 3),
        **pooled_m,
    }
    return metrics_summary, oof_df, per_fold_rows


def _build_candidate_queue(
    n_iter_hgbr: int,
    n_iter_gbr: int,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Build deterministic list of untuned baseline + randomized search configs."""
    untuned_hgbr = next(s for s in CANDIDATE_MODEL_SPECS if s.model_id == "hgbr_global_ratio_l2")
    untuned_gbr = next(s for s in CANDIDATE_MODEL_SPECS if s.model_id == "gbr_exact_global_ratio")

    candidates: list[dict[str, Any]] = [
        {
            "trial_id": 0,
            "family": "HistGradientBoostingRegressor",
            "is_untuned_baseline": True,
            "params": {k: v for k, v in untuned_hgbr.params.items() if k != "random_state"},
        }
    ]

    hgbr_samples = list(
        ParameterSampler(HGBR_SEARCH_SPACE, n_iter=n_iter_hgbr, random_state=random_state)
    )
    for i, p in enumerate(hgbr_samples, start=1):
        candidates.append(
            {
                "trial_id": i,
                "family": "HistGradientBoostingRegressor",
                "is_untuned_baseline": False,
                "params": p,
            }
        )

    offset = len(candidates)
    candidates.append(
        {
            "trial_id": offset,
            "family": "GradientBoostingRegressor",
            "is_untuned_baseline": True,
            "params": {k: v for k, v in untuned_gbr.params.items() if k != "random_state"},
        }
    )

    if n_iter_gbr > 0:
        gbr_samples = list(
            ParameterSampler(GBR_SEARCH_SPACE, n_iter=n_iter_gbr, random_state=random_state + 100)
        )
        for j, p in enumerate(gbr_samples, start=1):
            candidates.append(
                {
                    "trial_id": offset + j,
                    "family": "GradientBoostingRegressor",
                    "is_untuned_baseline": False,
                    "params": p,
                }
            )
    return candidates


def run_phase07_hpo(
    engineered_path: Path | None = None,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
    n_iter_hgbr: int = 20,
    n_iter_gbr: int = 5,
    issue_hour: int = DEFAULT_ISSUE_HOUR,
    write_outputs: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Optimize GBDT hyperparameters strictly on 2024 DayAheadExpandingCV.

    The 2025 holdout test split remains strictly untouched throughout tuning and
    model selection.
    """
    from src.utils.visualization import generate_phase07_figures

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

    candidates = _build_candidate_queue(
        n_iter_hgbr=n_iter_hgbr,
        n_iter_gbr=n_iter_gbr,
        random_state=RANDOM_STATE,
    )

    trial_records: list[dict[str, Any]] = []
    best_mae = float("inf")
    best_trial: dict[str, Any] | None = None
    best_oof_df: pd.DataFrame | None = None
    best_fold_rows: list[dict[str, Any]] | None = None

    untuned_hgbr_oof: pd.DataFrame | None = None
    untuned_hgbr_folds: list[dict[str, Any]] | None = None
    untuned_hgbr_rec: dict[str, Any] | None = None
    untuned_gbr_rec: dict[str, Any] | None = None

    for idx_c, cand in enumerate(candidates):
        cls_map = {
            "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
            "GradientBoostingRegressor": GradientBoostingRegressor,
        }
        est_cls = cls_map[cand["family"]]
        m_summary, oof_df, fold_rows = _evaluate_params_on_cv(
            estimator_cls=est_cls,
            params=cand["params"],
            train_pool=train_pool,
            fold_specs=fold_specs,
            fold_splits=fold_splits,
            feature_cols=feature_cols,
        )

        rec = {
            "trial_id": cand["trial_id"],
            "family": cand["family"],
            "is_untuned_baseline": cand["is_untuned_baseline"],
            "params_json": json.dumps(cand["params"], sort_keys=True),
            "param_loss": cand["params"].get("loss"),
            "param_learning_rate": cand["params"].get("learning_rate"),
            "param_n_iters": cand["params"].get("max_iter", cand["params"].get("n_estimators")),
            "param_max_depth": cand["params"].get("max_depth"),
            "param_max_leaf_nodes": cand["params"].get("max_leaf_nodes"),
            "param_min_samples_leaf": cand["params"].get("min_samples_leaf"),
            "param_l2_reg": cand["params"].get("l2_regularization"),
            "param_max_features": cand["params"].get("max_features", 1.0),
            "param_subsample": cand["params"].get("subsample", 1.0),
            **m_summary,
        }
        trial_records.append(rec)

        if cand["is_untuned_baseline"] and cand["family"] == "HistGradientBoostingRegressor":
            untuned_hgbr_oof = oof_df
            untuned_hgbr_folds = fold_rows
            untuned_hgbr_rec = rec
        if cand["is_untuned_baseline"] and cand["family"] == "GradientBoostingRegressor":
            untuned_gbr_rec = rec

        if m_summary["MAE (MW)"] < best_mae:
            best_mae = m_summary["MAE (MW)"]
            best_trial = {**cand, **m_summary}
            best_oof_df = oof_df
            best_fold_rows = fold_rows

        if verbose:
            tag = "UNTUNED" if cand["is_untuned_baseline"] else "TRIAL  "
            print(
                f"[{idx_c + 1:>2}/{len(candidates)}] {tag} #{cand['trial_id']:02d} "
                f"{cand['family']:<29} MAE={m_summary['MAE (MW)']:.3f} MW "
                f"WAPE={m_summary['WAPE (%)']:.3f}% ({m_summary['cv_total_fit_seconds']:.1f}s)",
                flush=True,
            )

    assert best_trial is not None and best_oof_df is not None and best_fold_rows is not None
    assert untuned_hgbr_rec is not None and untuned_hgbr_oof is not None and untuned_hgbr_folds is not None

    trials_df = pd.DataFrame(trial_records).sort_values("MAE (MW)", ascending=True).reset_index(drop=True)

    # Fit best tuned estimator on full 2023-2024 observed training pool (2025 untouched)
    best_cls = (
        HistGradientBoostingRegressor
        if best_trial["family"] == "HistGradientBoostingRegressor"
        else GradientBoostingRegressor
    )
    best_full_params = {**best_trial["params"], "random_state": RANDOM_STATE}
    tr_obs_full = train_pool.loc[train_pool["is_observed"]]
    t0 = time.perf_counter()
    best_estimator = best_cls(**best_full_params)
    best_estimator.fit(
        tr_obs_full[feature_cols],
        tr_obs_full["target_ratio_to_causal_level"].to_numpy(dtype="float64"),
    )
    best_full_fit_s = float(time.perf_counter() - t0)

    # Best tuned GBR trial as well for before/after comparison
    gbr_tuned_df = trials_df[
        (trials_df["family"] == "GradientBoostingRegressor") & (~trials_df["is_untuned_baseline"])
    ]
    best_gbr_rec = gbr_tuned_df.iloc[0].to_dict() if not gbr_tuned_df.empty else untuned_gbr_rec

    # Compute seasonal_naive_daytype reference on identical 2024 OOF hours
    oof_obs_mask = best_oof_df["is_observed"].to_numpy(dtype=bool)
    ref_baseline_m = compute_regression_metrics(
        best_oof_df.loc[oof_obs_mask, "actual_mw"],
        train_pool.loc[best_oof_df.index[oof_obs_mask], "load_latest_same_daytype_mw"],
    )

    before_after_rows = [
        {
            "label": "Baseline: seasonal_naive_daytype",
            "family": "Reference",
            "tuned": False,
            "cv_total_fit_seconds": 0.0,
            **ref_baseline_m,
        },
        {
            "label": "Untuned HistGBR (Phase 06)",
            "family": "HistGradientBoostingRegressor",
            "tuned": False,
            "cv_total_fit_seconds": untuned_hgbr_rec["cv_total_fit_seconds"],
            **{k: untuned_hgbr_rec[k] for k in ref_baseline_m},
        },
    ]
    best_hgbr_row = trials_df[trials_df["family"] == "HistGradientBoostingRegressor"].iloc[0]
    if not bool(best_hgbr_row["is_untuned_baseline"]):
        before_after_rows.append(
            {
                "label": f"Tuned HistGBR (Trial #{int(best_hgbr_row['trial_id'])})",
                "family": "HistGradientBoostingRegressor",
                "tuned": True,
                "cv_total_fit_seconds": float(best_hgbr_row["cv_total_fit_seconds"]),
                **{k: float(best_hgbr_row[k]) for k in ref_baseline_m},
            }
        )
    if untuned_gbr_rec is not None:
        before_after_rows.append(
            {
                "label": "Untuned Exact GBR (Phase 06)",
                "family": "GradientBoostingRegressor",
                "tuned": False,
                "cv_total_fit_seconds": untuned_gbr_rec["cv_total_fit_seconds"],
                **{k: untuned_gbr_rec[k] for k in ref_baseline_m},
            }
        )
    if best_gbr_rec is not None and not best_gbr_rec["is_untuned_baseline"]:
        before_after_rows.append(
            {
                "label": f"Tuned Exact GBR (Trial #{int(best_gbr_rec['trial_id'])})",
                "family": "GradientBoostingRegressor",
                "tuned": True,
                "cv_total_fit_seconds": float(best_gbr_rec["cv_total_fit_seconds"]),
                **{k: float(best_gbr_rec[k]) for k in ref_baseline_m},
            }
        )

    before_after_df = pd.DataFrame(before_after_rows).sort_values("MAE (MW)", ascending=True)

    # Fold-level comparison: untuned HGBR vs best tuned model
    fold_cmp_rows = []
    for u_row, t_row in zip(untuned_hgbr_folds, best_fold_rows):
        fold_cmp_rows.append(
            {
                "fold_id": t_row["fold_id"],
                "period_label": t_row["period_label"],
                "untuned_hgbr_mae_mw": u_row["MAE (MW)"],
                "tuned_best_mae_mw": t_row["MAE (MW)"],
                "mae_change_mw": round(t_row["MAE (MW)"] - u_row["MAE (MW)"], 3),
                "untuned_hgbr_wape_pct": u_row["WAPE (%)"],
                "tuned_best_wape_pct": t_row["WAPE (%)"],
            }
        )
    fold_comparison_df = pd.DataFrame(fold_cmp_rows)

    best_config_payload = {
        "selected_by": "Lowest 2024 DayAheadExpandingCV Pooled MAE (MW) — 2025 Holdout Untouched",
        "trial_id": int(best_trial["trial_id"]),
        "family": best_trial["family"],
        "target_mode": "ratio",
        "params": best_full_params,
        "feature_cols": feature_cols,
        "cv_metrics": {k: best_trial[k] for k in ref_baseline_m},
        "cv_total_fit_seconds": best_trial["cv_total_fit_seconds"],
        "full_2023_2024_fit_seconds": round(best_full_fit_s, 3),
        "train_pool_range": [train_pool.index.min().isoformat(), train_pool.index.max().isoformat()],
        "holdout_2025_untouched": True,
    }

    summary_payload = {
        "pipeline_phase": "Phase 07 — Hyperparameter Optimization",
        "search_method": f"Deterministic Randomized Search (ParameterSampler, seed={RANDOM_STATE}) over 6-fold DayAheadExpandingCV",
        "optimization_objective": "Minimize Pooled 2024 Out-of-Fold MAE (MW) reconstructed via causal level",
        "holdout_2025_untouched": True,
        "total_configs_evaluated": int(len(trials_df)),
        "total_cv_fits": int(len(trials_df) * len(fold_splits)),
        "total_search_compute_seconds": round(float(trials_df["cv_total_fit_seconds"].sum()), 2),
        "best_config": best_config_payload,
        "untuned_hgbr_mae_mw": float(untuned_hgbr_rec["MAE (MW)"]),
        "tuned_best_mae_mw": float(best_trial["MAE (MW)"]),
        "tuning_mae_improvement_mw": round(
            float(untuned_hgbr_rec["MAE (MW)"] - best_trial["MAE (MW)"]), 3
        ),
        "tuning_mae_improvement_pct": round(
            (1.0 - float(best_trial["MAE (MW)"]) / float(untuned_hgbr_rec["MAE (MW)"])) * 100.0,
            2,
        ),
        "gain_vs_seasonal_naive_pct": round(
            (1.0 - float(best_trial["MAE (MW)"]) / float(ref_baseline_m["MAE (MW)"])) * 100.0,
            2,
        ),
        "before_after_comparison": before_after_df.to_dict(orient="records"),
    }

    output_paths: dict[str, str] = {}
    figure_paths: dict[str, str] = {}
    if write_outputs:
        dirs = resolve_output_dirs(artifacts_dir=artifacts_dir, figures_dir=figures_dir)
        fig_dir = dirs["figures"]
        mod_dir = dirs["models"]
        proc_dir = dirs["processed"]
        rep_dir = dirs["experiments"]
        for d in (mod_dir, proc_dir, rep_dir, fig_dir):
            d.mkdir(parents=True, exist_ok=True)

        best_model_path = mod_dir / "phase07_best_tuned_model.joblib"
        joblib.dump(
            {
                "estimator": best_estimator,
                "config": best_config_payload,
                "feature_cols": feature_cols,
            },
            best_model_path,
        )
        output_paths["best_tuned_model_joblib"] = str(best_model_path)

        oof_out = best_oof_df.rename(columns={"pred_mw": "tuned_best_mw"}).copy()
        oof_out["untuned_hgbr_mw"] = untuned_hgbr_oof["pred_mw"].to_numpy(dtype="float64")
        oof_parquet = proc_dir / "phase07_tuned_cv_predictions_2024.parquet"
        oof_out.to_parquet(oof_parquet)
        output_paths["tuned_oof_parquet"] = str(oof_parquet)

        trials_csv = rep_dir / "phase07_hpo_trials.csv"
        trials_df.to_csv(trials_csv, index=False)
        output_paths["hpo_trials_csv"] = str(trials_csv)

        ba_csv = rep_dir / "phase07_before_after_comparison.csv"
        before_after_df.to_csv(ba_csv, index=False)
        output_paths["before_after_csv"] = str(ba_csv)

        fold_cmp_csv = rep_dir / "phase07_fold_before_after.csv"
        fold_comparison_df.to_csv(fold_cmp_csv, index=False)
        output_paths["fold_before_after_csv"] = str(fold_cmp_csv)

        best_cfg_json = rep_dir / "phase07_best_config.json"
        best_cfg_json.write_text(json.dumps(best_config_payload, indent=2) + "\n", encoding="utf-8")
        output_paths["best_config_json"] = str(best_cfg_json)

        summary_json = rep_dir / "phase07_summary.json"
        summary_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        output_paths["summary_json"] = str(summary_json)

        figure_paths = generate_phase07_figures(
            trials_df=trials_df,
            fold_comparison_df=fold_comparison_df,
            before_after_df=before_after_df,
            figures_dir=fig_dir,
        )

    return {
        "trials_df": trials_df,
        "before_after_df": before_after_df,
        "fold_comparison_df": fold_comparison_df,
        "best_config": best_config_payload,
        "summary_payload": summary_payload,
        "output_paths": output_paths,
        "figure_paths": figure_paths,
    }
