"""CLI entry point for Phase 05: Expanding-Window Time-Series Cross-Validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.validation_cv import run_phase05_cv  # noqa: E402


def main() -> None:
    res = run_phase05_cv(write_outputs=True)
    summary = res["cv_summary"]

    print("=== PHASE 05: EXPANDING-WINDOW TIME-SERIES CROSS-VALIDATION ===")
    print(f"Splitter           : {summary['splitter']}")
    print(f"Issue hour         : D-1 {summary['issue_hour']:02d}:00")
    print(f"Train/CV pool      : {summary['train_pool_range'][0]} -> {summary['train_pool_range'][1]}")
    print(f"Holdout untouched  : {summary['holdout_2025_untouched']}")
    print(f"Folds / OOF rows   : {summary['n_folds']} folds | {summary['total_oof_rows']} rows ({summary['total_oof_observed_rows']} observed)")

    print("\n--- Fold Geometry Metadata ---")
    print(
        res["folds_df"][
            [
                "fold_id",
                "period_label",
                "train_start",
                "train_end",
                "val_start",
                "val_end",
                "n_train_rows",
                "n_val_rows",
                "n_val_days",
                "gap_hours",
            ]
        ].to_string(index=False)
    )

    print("\n--- Pooled Out-of-Fold (2024 CV) & Mean Across Folds ---")
    print(json.dumps(summary["model_cv_summary"], indent=2))

    print("\n--- Generated Artifacts ---")
    for name, path in {**res["output_paths"], **res["figure_paths"]}.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
