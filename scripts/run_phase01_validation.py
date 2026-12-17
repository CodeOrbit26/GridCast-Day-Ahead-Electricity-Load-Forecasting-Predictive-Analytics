"""CLI entry point for Phase 01: Data Acquisition, Validation, and Causal Cleaning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validation import run_phase01_pipeline  # noqa: E402


def main() -> None:
    result = run_phase01_pipeline(write_outputs=True)
    summary = result["dataset_summary"]
    quality = result["data_quality_report"]

    print("=== PHASE 01: DATA ACQUISITION AND VALIDATION ===")
    print(f"Source file        : {summary['source_path']}")
    print(f"Source SHA-256     : {summary['source_sha256']}")
    print(f"Raw preserved      : {quality['raw_file_preserved']}")
    print(f"Timezone / Freq    : {summary['timezone']} / {summary['frequency']}")
    print(f"Range              : {summary['start_timestamp']} -> {summary['end_timestamp']}")
    print(f"Rows (raw -> clean): {quality['before_cleaning']['rows']} -> {quality['after_cleaning']['rows']}")
    print(f"Duplicates (excess): {result['duplicate_report']['duplicate_timestamp_excess_count']}")
    print(f"Missing intervals  : {result['continuity_report']['missing_hourly_intervals_count']}")
    print(f"DST anomalies      : {result['dst_report']['dst_anomalies_detected']}")
    print(
        f"Missing demand     : {quality['before_cleaning']['missing_demand_hours']} -> "
        f"{quality['after_cleaning']['missing_demand_hours']} "
        f"(causally imputed: {quality['after_cleaning']['imputed_demand_hours']})"
    )
    print(
        f"Outliers flagged   : IQR={result['outlier_summary']['iqr_flagged_count']}, "
        f"Hourly ModZ={result['outlier_summary']['hourly_robust_z_flagged_count']} "
        f"(deleted={result['outlier_summary']['records_deleted']})"
    )
    print(f"Overall status     : {quality['overall_status']}")
    print("\n--- Yearly Summary (Clean) ---")
    print(json.dumps(summary["yearly_breakdown"], indent=2))
    print("\n--- Generated Artifacts ---")
    for name, path in result["output_paths"].items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
