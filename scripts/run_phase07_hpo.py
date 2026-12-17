"""CLI entry point for Phase 07: Hyperparameter Optimization (2024 CV Only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.tuning import run_phase07_hpo  # noqa: E402


def main() -> None:
    res = run_phase07_hpo(n_iter_hgbr=20, n_iter_gbr=5, write_outputs=True, verbose=True)
    summary = res["summary_payload"]

    print("\n=== PHASE 07: HYPERPARAMETER OPTIMIZATION ===")
    print(f"Search method      : {summary['search_method']}")
    print(f"Objective          : {summary['optimization_objective']}")
    print(f"2025 holdout safe  : {summary['holdout_2025_untouched']}")
    print(
        f"Configs / Fits     : {summary['total_configs_evaluated']} configs "
        f"({summary['total_cv_fits']} fits) in {summary['total_search_compute_seconds']:.1f}s"
    )
    print(
        f"Untuned -> Tuned   : {summary['untuned_hgbr_mae_mw']:.3f} MW -> "
        f"{summary['tuned_best_mae_mw']:.3f} MW "
        f"(delta={-summary['tuning_mae_improvement_mw']:+.3f} MW, "
        f"+{summary['tuning_mae_improvement_pct']:.2f}%)"
    )

    print("\n--- Best Model Configuration (Selected strictly on 2024 CV) ---")
    print(json.dumps(summary["best_config"], indent=2))

    print("\n--- Before vs. After Comparison (2024 CV) ---")
    print(res["before_after_df"].to_string(index=False))

    print("\n--- Top 10 Search Trials ---")
    cols = [
        "trial_id",
        "family",
        "is_untuned_baseline",
        "param_loss",
        "param_learning_rate",
        "param_n_iters",
        "param_max_depth",
        "param_max_leaf_nodes",
        "param_min_samples_leaf",
        "param_l2_reg",
        "param_max_features",
        "param_subsample",
        "MAE (MW)",
        "WAPE (%)",
        "cv_total_fit_seconds",
    ]
    print(res["trials_df"][cols].head(10).to_string(index=False))

    print("\n--- Generated Artifacts ---")
    for name, path in {**res["output_paths"], **res["figure_paths"]}.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
