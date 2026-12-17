"""CLI entry point for Phase 04: Leakage-Safe Feature Engineering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.pipeline import run_phase04_feature_engineering  # noqa: E402


def main() -> None:
    res = run_phase04_feature_engineering(write_outputs=True)
    summary = res["summary_payload"]
    corr_summary = res["correlation_summary"]

    print("=== PHASE 04: FEATURE ENGINEERING ===")
    print(json.dumps(summary, indent=2))
    print("\n--- Top 10 Correlations with demand_mw (Train Only) ---")
    for row in corr_summary["top_10_by_abs_corr_demand_mw"]:
        print(
            f"  {row['feature']:<34} pearson={row['pearson_demand_mw']:+.4f} "
            f"spearman={row['spearman_demand_mw']:+.4f}"
        )
    print("\n--- Top 10 Correlations with Normalized Ratio (y / roll24, Train Only) ---")
    for row in corr_summary["top_10_by_abs_corr_target_ratio"]:
        print(
            f"  {row['feature']:<34} pearson={row['pearson_target_ratio']:+.4f} "
            f"spearman={row['spearman_target_ratio']:+.4f}"
        )
    print(f"\nCollinear feature pairs (|r| >= 0.90): {corr_summary['collinear_pairs_ge_0_90_count']}")
    print("\n--- Generated Artifacts ---")
    for name, path in res["output_paths"].items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
