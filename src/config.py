"""Central YAML-backed configuration, schemas, physical bounds, and canonical paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _resolve_project_root() -> Path:
    """Resolve repository root cleanly across editable, wheel, and CLI invocations."""
    env_root = os.environ.get("DAY_AHEAD_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    pkg_root = Path(__file__).resolve().parents[1]
    if (pkg_root / "configs" / "forecast_config.yaml").exists():
        return pkg_root
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "configs" / "forecast_config.yaml").exists():
            return candidate
    return pkg_root


PROJECT_ROOT: Path = _resolve_project_root()
CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "forecast_config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load repository YAML configuration."""
    src = Path(config_path) if config_path is not None else CONFIG_PATH
    with src.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CONFIG: dict[str, Any] = load_config()

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RAW_DEMAND_PATH: Path = PROJECT_ROOT / CONFIG["data"]["raw_path"]
PROCESSED_DATA_DIR: Path = PROJECT_ROOT / CONFIG["data"]["processed_dir"]
EXTERNAL_DATA_DIR: Path = PROJECT_ROOT / CONFIG["data"]["external_dir"]

MODELS_DIR: Path = PROJECT_ROOT / CONFIG["paths"]["models_dir"]
REPORTS_DIR: Path = PROJECT_ROOT / CONFIG["paths"]["reports_dir"]
MARKDOWN_REPORTS_DIR: Path = REPORTS_DIR
REPORT_FIGURES_DIR: Path = PROJECT_ROOT / CONFIG["paths"]["figures_dir"]
EXPERIMENTS_DIR: Path = PROJECT_ROOT / CONFIG["paths"]["experiments_dir"]
FORECASTS_DIR: Path = PROJECT_ROOT / CONFIG["paths"]["forecasts_dir"]
LOGS_DIR: Path = PROJECT_ROOT / CONFIG["paths"]["logs_dir"]

# Compatibility aliases for modular callers expecting structured outputs directory
ARTIFACTS_DIR: Path = REPORTS_DIR

SEASON_MAP: dict[int, str] = {int(k): str(v) for k, v in CONFIG["seasons"].items()}
SEASON_ORDER: tuple[str, ...] = ("Winter", "Summer", "Monsoon", "Post-monsoon")

CLEAN_DEMAND_PARQUET_PATH: Path = PROJECT_ROOT / CONFIG["data"]["clean_parquet"]
CLEAN_DEMAND_CSV_PATH: Path = PROJECT_ROOT / CONFIG["data"]["clean_csv"]

TIMESTAMP_COL: str = str(CONFIG["data"]["timestamp_col"])
TARGET_COL: str = str(CONFIG["data"]["target_col"])
EXOGENOUS_COLS: tuple[str, ...] = tuple(CONFIG["data"]["exogenous_cols"])
REQUIRED_RAW_COLS: tuple[str, ...] = (TIMESTAMP_COL, TARGET_COL, *EXOGENOUS_COLS)

TIMEZONE: str = str(CONFIG["data"]["timezone"])
EXPECTED_FREQ: str = str(CONFIG["data"]["expected_freq"])

DEMAND_MIN_EXCLUSIVE_MW: float = float(CONFIG["validation"]["demand_min_exclusive_mw"])
DEMAND_MAX_PLAUSIBLE_MW: float = float(CONFIG["validation"]["demand_max_plausible_mw"])
TEMP_MIN_C: float = float(CONFIG["validation"]["temp_min_c"])
TEMP_MAX_C: float = float(CONFIG["validation"]["temp_max_c"])
HUMIDITY_MIN_PCT: int = int(CONFIG["validation"]["humidity_min_pct"])
HUMIDITY_MAX_PCT: int = int(CONFIG["validation"]["humidity_max_pct"])
VALID_HOLIDAY_VALUES: tuple[int, ...] = tuple(int(v) for v in CONFIG["validation"]["valid_holiday_values"])
MIN_WARMUP_HOURS: int = int(CONFIG["validation"]["min_warmup_hours"])

TRAIN_END: str = str(CONFIG["forecasting"]["train_end"])
TEST_START: str = str(CONFIG["forecasting"]["test_start"])
DEFAULT_ISSUE_HOUR: int = int(CONFIG["forecasting"]["default_issue_hour"])
MARKET_ISSUE_HOUR: int = int(CONFIG["forecasting"]["market_issue_hour"])
APPROVED_MODEL_PATH: Path = MODELS_DIR / str(CONFIG["forecasting"]["approved_model_filename"])
MODEL_VERSION: str = str(CONFIG["forecasting"]["approved_model_version"])

RANDOM_STATE: int = int(CONFIG["project"]["random_state"])


def resolve_output_dirs(
    artifacts_dir: Path | None = None,
    *,
    figures_dir: Path | None = None,
    figures_subdir: str | None = None,
    reports_dir: Path | None = None,
    models_dir: Path | None = None,
    md_reports_dir: Path | None = None,
) -> dict[str, Path]:
    """Resolve processed, experiments, models, figures, and markdown report directories."""
    if artifacts_dir is not None:
        root = Path(artifacts_dir)
        processed = root / "processed"
        experiments = Path(reports_dir) if reports_dir is not None else (root / "reports")
        models = Path(models_dir) if models_dir is not None else (root / "models")
    else:
        processed = PROCESSED_DATA_DIR
        experiments = Path(reports_dir) if reports_dir is not None else EXPERIMENTS_DIR
        models = Path(models_dir) if models_dir is not None else MODELS_DIR

    default_fig = (REPORT_FIGURES_DIR / figures_subdir) if figures_subdir else REPORT_FIGURES_DIR
    figures = Path(figures_dir) if figures_dir is not None else default_fig
    md_reports = Path(md_reports_dir) if md_reports_dir is not None else MARKDOWN_REPORTS_DIR
    return {
        "processed": processed,
        "experiments": experiments,
        "models": models,
        "figures": figures,
        "md_reports": md_reports,
    }
