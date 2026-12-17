"""Data ingestion, schema validation, causal cleaning, and EDA."""

from src.data.eda import load_validated_demand, run_phase02_eda
from src.data.ingestion import compute_file_sha256, load_raw_demand
from src.data.validation import run_phase01_pipeline

__all__ = [
    "compute_file_sha256",
    "load_raw_demand",
    "load_validated_demand",
    "run_phase01_pipeline",
    "run_phase02_eda",
]
