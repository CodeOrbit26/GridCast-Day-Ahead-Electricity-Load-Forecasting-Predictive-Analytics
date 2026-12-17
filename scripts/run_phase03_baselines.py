"""CLI entry point for Phase 03: Leakage-Free Baseline Forecasting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.baselines import run_phase03_baselines  # noqa: E402


def main() -> None:
    res = run_phase03_baselines(write_outputs=True)
    payload = res["report_payload"]

    print("=== PHASE 03: BASELINE FORECASTING (2025 HOLDOUT) ===")
    print(f"Holdout window     : {payload['holdout_start']} -> {payload['holdout_end']}")
    print(
        f"Hours              : issued={payload['issued_forecast_hours']} | "
        f"observed={payload['evaluated_observed_hours']} | "
        f"excluded_imputed={payload['excluded_imputed_hours']}"
    )
    print(f"Primary issue hour : D-1 {payload['primary_issue_hour']:02d}:00")
    print(f"Best baseline      : {payload['best_baseline']} ({payload['best_baseline_display_name']})")
    print("\n--- Primary Holdout Leaderboard (Issue D-1 23:00) ---")
    print(res["leaderboard_primary"].to_string())
    print(f"\n--- Earlier Market Cutoff Sensitivity (Issue D-1 {payload['market_sensitivity_issue_hour']:02d}:00) ---")
    print(res["leaderboard_market"].to_string())
    print("\n--- Day-Type MAPE (%) Breakdown (Primary Issue Hour) ---")
    day_type_mape = {
        dt: {m: round(vals["MAPE (%)"], 2) for m, vals in mdict.items()}
        for dt, mdict in payload["metrics_by_day_type_primary"].items()
    }
    print(json.dumps(day_type_mape, indent=2))
    print("\n--- Generated Artifacts ---")
    for name, path in {**res["output_paths"], **res["figure_paths"]}.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
