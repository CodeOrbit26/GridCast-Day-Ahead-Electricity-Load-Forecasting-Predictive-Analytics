"""CLI entry point for Phase 08: Comprehensive Error Analysis (2024 CV Only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.error_analysis import run_phase08_error_analysis  # noqa: E402


def main() -> None:
    res = run_phase08_error_analysis(write_outputs=True)
    m = res["overall_metrics"]
    rs = res["residual_stats"]

    print("\n=== PHASE 08: COMPREHENSIVE ERROR ANALYSIS (2024 CV ONLY) ===")
    print(f"2025 Holdout Untouched : {res['holdout_2025_untouched']}")
    print(f"Observed 2024 Hours    : {rs['n_observed_hours']} (Excluded imputed: {rs['n_imputed_excluded_hours']})")
    print(f"Overall Tuned Metrics  : {json.dumps(m)}")
    print(
        f"Residual Stats         : mean={rs['mean_bias_mw']:+.3f} MW, median={rs['median_bias_mw']:+.3f} MW, "
        f"std={rs['std_mw']:.3f} MW, skew={rs['skewness']:.3f}, kurtosis={rs['excess_kurtosis']:.3f}"
    )
    print(f"Residual Autocorrel    : {json.dumps(rs['residual_autocorrelation'])}")

    print("\n--- Demand Regimes ---")
    print(res["regime_df"][["demand_regime", "n_hours", "MAE (MW)", "RMSE (MW)", "WAPE (%)", "MBE (MW)", "Max AbsErr (MW)"]].to_string(index=False))

    print("\n--- Holiday Status ---")
    print(res["holiday_df"][["holiday_status", "n_hours", "MAE (MW)", "WAPE (%)", "MBE (MW)", "Max AbsErr (MW)"]].to_string(index=False))

    print("\n--- Unpredicted Weather Shocks (T_D - T_{D-1}) ---")
    print(res["weather_shock_df"][["temp_shock_bin", "n_hours", "MAE (MW)", "WAPE (%)", "MBE (MW)", "Max AbsErr (MW)"]].to_string(index=False))

    print("\n--- Severe Error Attribution (|Err| >= 40 MW and >= 30 MW) ---")
    print(res["attribution_df"].to_string(index=False))

    print("\n--- Top 12 Worst Forecast Days (2024) ---")
    cols = ["date", "weekday", "fold_id", "MAE (MW)", "WAPE (%)", "MBE (MW)", "Max AbsErr (MW)", "daily_temp_delta_c", "day_load_jump_mw", "failure_category"]
    print(res["worst_days_df"][cols].to_string(index=False))

    print("\n--- Generated Error Figures ---")
    for k, v in res["figure_paths"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
