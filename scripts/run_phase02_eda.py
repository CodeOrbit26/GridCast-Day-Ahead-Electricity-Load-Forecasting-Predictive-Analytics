"""CLI entry point for Phase 02: Exploratory Data Analysis and Figure Generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.eda import run_phase02_eda  # noqa: E402


def main() -> None:
    result = run_phase02_eda(write_outputs=True)
    summary = result["eda_summary"]

    print("=== PHASE 02: EXPLORATORY DATA ANALYSIS ===")
    print("Overall Distribution:", json.dumps(summary["overall_distribution"], indent=2))
    print("Trend & Growth:", json.dumps(summary["trend_and_growth"], indent=2))
    print("Weekly Summary:", json.dumps(summary["weekly_summary"], indent=2))
    print("MSTL Decomposition:", json.dumps(summary["mstl_decomposition"], indent=2))
    print("ACF/PACF Key Lags:", json.dumps(summary["autocorrelation"], indent=2))
    print("Exogenous Associations:", json.dumps(summary["exogenous_relationships"], indent=2))
    print("Outliers & Missing:", json.dumps(summary["outliers_and_missing"], indent=2))
    print("\nGenerated Figures:")
    for name, path in result["figure_paths"].items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
