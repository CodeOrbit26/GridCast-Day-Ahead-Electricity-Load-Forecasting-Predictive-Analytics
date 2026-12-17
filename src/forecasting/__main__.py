"""Module entrypoint enabling ``python -m src.forecasting predict --date YYYY-MM-DD``."""

from __future__ import annotations

from src.forecasting.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
