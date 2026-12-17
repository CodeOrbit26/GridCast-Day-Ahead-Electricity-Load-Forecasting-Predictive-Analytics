"""CLI entry point for Phase 09: Final Model Evaluation on 2025 Untouched Holdout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.final_evaluation import run_phase09_final_evaluation  # noqa: E402


def main() -> None:
    res = run_phase09_final_evaluation(n_perm_repeats=5, write_outputs=True)
    sp = res["summary_payload"]

    print("\n=== PHASE 09: FINAL MODEL EVALUATION (UNSEEN 2025 HOLDOUT) ===")
    print(f"Status          : {sp['evaluation_status']}")
    print(f"Test Window     : {sp['test_window']['start']} -> {sp['test_window']['end']} ({sp['test_window']['observed_hours']} observed / {sp['test_window']['total_hours']} total)")
    print(f"Final Tuned GBR : {json.dumps(sp['final_test_metrics_tuned_best'])}")
    print(f"Best Baseline   : {json.dumps(sp['best_baseline_test_metrics'])}")
    print(f"Improvement     : -{sp['improvement_vs_best_baseline']['mae_reduction_mw']:.3f} MW MAE (-{sp['improvement_vs_best_baseline']['mae_reduction_pct']:.2f}%)")

    print("\n--- 2025 Final Test Leaderboard ---")
    print(res["leaderboard_df"].to_string())

    print("\n--- 2024 CV vs 2025 Holdout Generalization ---")
    print(res["cv_vs_test_df"].to_string(index=False))

    print("\n--- Daily Stability & Peak Metrics (2025) ---")
    print(json.dumps(sp["stability_stats"], indent=2))
    print("Peak exceedance (>2024 max):", json.dumps(sp["peak_exceedance_2025_vs_2024"]))

    print("\n--- Explainability: Group Permutation Importance (2025) ---")
    print(res["group_perm_df"].to_string(index=False))

    print("\n--- Explainability: Top 10 & Bottom 5 Features (MW Perm Importance) ---")
    print(res["perm_periods_df"][["feature", "perm_mae_increase_mean_mw", "tree_impurity_importance", "Winter_perm_mae_mw", "Summer_perm_mae_mw", "Monsoon_perm_mae_mw", "Post-monsoon_perm_mae_mw"]].head(10).to_string(index=False))
    print("Bottom 5:")
    print(res["perm_periods_df"][["feature", "perm_mae_increase_mean_mw", "tree_impurity_importance"]].tail(5).to_string(index=False))
    print("Seasonal Rank Correlations:", json.dumps(sp["explainability"]["importance_rank_correlations"]))

    print("\n--- Generated Final Visualizations ---")
    for k, v in res["figure_paths"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
