"""Standardized forecast evaluation metrics and comparison tables."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def compute_regression_metrics(
    actual: pd.Series | np.ndarray,
    pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, WAPE, sMAPE, Mean Bias Error (MBE), and R2.

    Sign convention:
        MBE (MW) = mean(pred - actual), so positive MBE indicates over-forecasting
        and negative MBE indicates under-forecasting.
    """
    y_true = np.asarray(actual, dtype="float64")
    y_pred = np.asarray(pred, dtype="float64")

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: actual {y_true.shape} vs. pred {y_pred.shape}.")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty array.")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Actual and predicted arrays must contain only finite values.")

    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mbe = float(np.mean(err))

    # MAPE only valid on strictly nonzero targets
    nonzero_mask = y_true != 0.0
    if not nonzero_mask.all():
        raise ValueError("MAPE cannot be computed when target values equal zero.")
    mape = float(np.mean(abs_err[nonzero_mask] / np.abs(y_true[nonzero_mask])) * 100.0)

    sum_abs_actual = float(np.sum(np.abs(y_true)))
    if sum_abs_actual == 0.0:
        raise ValueError("WAPE cannot be computed when total absolute demand equals zero.")
    wape = float(np.sum(abs_err) / sum_abs_actual * 100.0)

    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom > 0, (2.0 * abs_err) / denom, 0.0)) * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "MAE (MW)": round(mae, 3),
        "RMSE (MW)": round(rmse, 3),
        "MAPE (%)": round(mape, 3),
        "WAPE (%)": round(wape, 3),
        "sMAPE (%)": round(smape, 3),
        "MBE (MW)": round(mbe, 3),
        "R2": round(r2, 4),
    }


def evaluate_predictions_table(
    df_preds: pd.DataFrame,
    model_cols: Sequence[str],
    actual_col: str = "actual_mw",
    observed_mask_col: str | None = "is_observed",
) -> pd.DataFrame:
    """Build a sorted model comparison table over observed evaluation records."""
    eval_df = df_preds
    if observed_mask_col is not None and observed_mask_col in df_preds.columns:
        eval_df = df_preds.loc[df_preds[observed_mask_col]].copy()

    rows = {}
    for col in model_cols:
        rows[col] = compute_regression_metrics(eval_df[actual_col], eval_df[col])

    table = pd.DataFrame(rows).T
    table.index.name = "model"
    return table.sort_values("MAE (MW)", ascending=True)


def compute_hourly_error_breakdown(
    df_preds: pd.DataFrame,
    model_cols: Sequence[str],
    actual_col: str = "actual_mw",
    observed_mask_col: str | None = "is_observed",
) -> pd.DataFrame:
    """Compute hourly MAE and MAPE by hour of day (0..23) for each model."""
    eval_df = df_preds
    if observed_mask_col is not None and observed_mask_col in df_preds.columns:
        eval_df = df_preds.loc[df_preds[observed_mask_col]].copy()

    records: list[dict[str, float | int | str]] = []
    for hour, grp in eval_df.groupby(eval_df.index.hour):
        y = grp[actual_col].to_numpy(dtype="float64")
        for col in model_cols:
            yhat = grp[col].to_numpy(dtype="float64")
            err = yhat - y
            records.append(
                {
                    "hour": int(hour),
                    "model": col,
                    "mae_mw": round(float(np.mean(np.abs(err))), 3),
                    "rmse_mw": round(float(np.sqrt(np.mean(err ** 2))), 3),
                    "mape_pct": round(float(np.mean(np.abs(err) / y) * 100.0), 3),
                    "mbe_mw": round(float(np.mean(err)), 3),
                }
            )
    return pd.DataFrame(records)


def build_experiment_comparison_table(
    df_preds: pd.DataFrame,
    model_cols: Sequence[str],
    reference_model: str,
    actual_col: str = "actual_mw",
    observed_mask_col: str | None = "is_observed",
) -> pd.DataFrame:
    """Create sorted leaderboard including MAE delta and % gain vs reference baseline."""
    table = evaluate_predictions_table(
        df_preds=df_preds,
        model_cols=model_cols,
        actual_col=actual_col,
        observed_mask_col=observed_mask_col,
    )
    if reference_model not in table.index:
        raise ValueError(f"Reference model '{reference_model}' missing from predictions.")
    ref_mae = float(table.loc[reference_model, "MAE (MW)"])
    table["Delta MAE vs Ref (MW)"] = (table["MAE (MW)"] - ref_mae).round(3)
    table["MAE Gain vs Ref (%)"] = ((1.0 - table["MAE (MW)"] / ref_mae) * 100.0).round(2)
    return table
