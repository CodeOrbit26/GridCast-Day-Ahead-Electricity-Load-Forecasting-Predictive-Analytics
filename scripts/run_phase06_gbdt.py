"""CLI entry point for Phase 06: Gradient Boosting CV Experiments (2025 Holdout Untouched)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.training import run_phase06_gbdt_cv  # noqa: E402


def main() -> None:
    res = run_phase06_gbdt_cv(write_outputs=True)
    summary = res["summary_payload"]

    print("=== PHASE 06: GRADIENT BOOSTING MODELS (2024 EXPANDING CV) ===")
    print(f"Train/CV pool      : {summary['train_pool_range'][0]} -> {summary['train_pool_range'][1]}")
    print(f"2025 holdout safe  : {summary['holdout_2025_untouched']}")
    print(f"Evaluated OOF hrs  : {summary['cv_evaluated_observed_hours']} across {summary['n_folds']} folds")
    print(f"Best GBDT model    : {summary['best_gbdt_model']}")

    print("\n--- Unified 2024 CV Leaderboard (Baselines + Ridge + GBDT Strategies) ---")
    print(res["comparison_table"].to_string())

    print("\n--- Experiment Tracking & Training Times ---")
    cols = [
        "model_id",
        "strategy",
        "target_mode",
        "cv_total_fit_seconds",
        "full_train_fit_seconds",
        "MAE (MW)",
        "WAPE (%)",
        "mae_gain_vs_seasonal_naive_pct",
    ]
    print(res["experiments_df"][cols].to_string(index=False))

    print("\n--- Algorithm Compatibility Justification ---")
    print(json.dumps(summary["algorithm_compatibility"], indent=2))

    print("\n--- Generated Artifacts ---")
    for name, path in {**res["output_paths"], **res["figure_paths"]}.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
