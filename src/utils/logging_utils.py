"""Structured logging setup for operational day-ahead load forecasting."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_forecast_logging(
    log_path: Path | None = None,
    level: int = logging.INFO,
    enable_stream: bool = True,
    logger_name: str = "day_ahead_load_forecaster.production",
) -> logging.Logger:
    """Configure dedicated logger writing operational events to file and optionally stderr."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    # Reset handlers cleanly so repeated programmatic/CLI calls never duplicate log lines
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    if enable_stream:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

    if log_path is not None:
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
