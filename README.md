# Day-Ahead Electricity Load Forecaster

An end-to-end, reproducible, leakage-safe machine learning system that forecasts the next **24 hourly electricity demand values (MW)** (`00:00–23:00`) issued at `D-1 23:00 IST`. It combines causal data validation, exploratory diagnostics, statistical baselines, a `63`-feature leakage-guarded engineering pipeline, custom expanding-window cross-validation, gradient boosting with hyperparameter optimization, failure attribution analysis, executed Jupyter notebooks, and a tested production CLI.

---

## 1. Project Overview

Short-term utility load forecasting requires generating an entire next-day `24`-hour schedule without accessing unrealized target demand or unforecasted future weather. This repository implements both the full experimental research workflow (Phases `01–09`) and the operational forecasting application (`src.forecasting` / `forecast-load`) in a clean, modular Python codebase tested end-to-end on macOS.

---

## 2. Research Objective

> **"How accurately can we forecast tomorrow's hourly demand, and when do we fail?"**

- **Accuracy Gain (`2025` Unseen Holdout, `8,745` observed hours):** The frozen tuned `GradientBoostingRegressor` (`Trial #24`) reduces MAE by **`22.96%`** vs. the strongest statistical baseline (`11.874 MW` vs. `15.412 MW`, `WAPE = 2.763%`, `R² = 0.9726`).
- **Root-Cause Failure Attribution (`2024` Expanding CV):** **`58.09%`** of extreme hourly errors (`|err| >= 40 MW`, `N = 136` hours) coincide with unpredicted Day-$D$ temperature shocks (`|ΔT| >= 1.5°C`) unavailable at `D-1 23:00` without numerical weather prediction (NWP) forecasts.

---

## 3. Architecture

All reusable ML, evaluation, visualization, and production CLI logic lives under `src/`, driven by declarative configuration in [`configs/forecast_config.yaml`](configs/forecast_config.yaml):

```text
day-ahead-load-forecaster/
├── configs/
│   └── forecast_config.yaml        # Paths, physical bounds, timezone, cutoffs & random seed
├── data/
│   ├── raw/
│   │   └── regional_demand_hourly.csv  # Immutable raw dataset (SHA-256 verified)
│   ├── processed/                  # Clean Parquets, engineered features & CV/test predictions
│   └── external/                   # Provenance note on bundled weather covariates
├── notebooks/                      # Executed chronological walkthrough notebooks
│   ├── 01_data_validation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_baseline_forecasting.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_time_series_validation.ipynb
│   ├── 06_gradient_boosting.ipynb
│   └── 07_error_analysis.ipynb
├── src/
│   ├── config.py                   # YAML config loader & portable project root resolver
│   ├── data/                       # ingestion.py, validation.py, eda.py
│   ├── features/                   # registry.py, calendar.py, historical_load.py, weather.py, pipeline.py
│   ├── models/                     # baselines.py, estimators.py, training.py, tuning.py
│   ├── evaluation/                 # metrics.py, validation_cv.py, error_analysis.py, final_evaluation.py
│   ├── forecasting/                # pipeline.py, __main__.py (`python -m src.forecasting`)
│   └── utils/                      # splitting.py, logging_utils.py, visualization.py
├── models/                         # Serialized .joblib artifacts (scaler + Phase 06/07 models)
├── reports/
│   ├── *.md                        # Narrative phase, explainability & audit reports
│   ├── experiments/                # Structured experiment CSVs and JSON summaries
│   ├── figures/                    # 34 diagnostic charts (+ error_analysis/ & final_evaluation/)
│   ├── forecasts/                  # Generated operational forecast CSVs & metadata JSONs
│   └── logs/                       # Structured operational pipeline logs
├── scripts/                        # Reproducible CLI drivers (run_phase01..run_phase09)
├── tests/                          # Automated unit, leakage, CV & CLI integration suite
├── backend/                        # FastAPI web API + tests reusing src/ ML engine directly
├── frontend/                       # React + TypeScript + Vite + Tailwind + Recharts web UI
├── docs/                           # DATA_DICTIONARY, ARCHITECTURE, METHODOLOGY, EXPERIMENTS, RESULTS, LIMITATIONS, WEB_APP_AND_DEPLOYMENT
├── render.yaml                     # Render backend blueprint
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

**Design Highlights:**
- **Causal Cutoff Guarding:** Every feature builder, rolling statistic, baseline, cross-validator fold, and CLI run enforces `issue_ts = (D - 1, 23:00)` and hard-blocks future-day telemetry.
- **Target Ratio Framing for Growth Extrapolation:** Rather than predicting raw MW directly (which clips near the `2023–2024` ceiling of `631.6 MW`), the approved model predicts $r_t = y_t / \text{load\_issue\_roll24\_mean\_mw}_{D-1}$ and reconstructs $\hat{y}_t = \hat{r}_t \times \text{load\_issue\_roll24\_mean\_mw}_{D-1}$, generalizing cleanly up to `675.0 MW` in `2025`.

---

## 4. Dataset Information

- **File:** [`data/raw/regional_demand_hourly.csv`](data/raw/regional_demand_hourly.csv) (`946,099` bytes, immutable, `SHA-256: 062af381034955ff220fa01c459674ee17ac89d2004bd4f6902b104845d1ce13`).
- **Span & Resolution:** `26,304` consecutive hours from `2023-01-01 00:00:00+05:30` to `2025-12-31 23:00:00+05:30` (`Asia/Kolkata`, `UTC+05:30`, `0` DST transitions).
- **Columns:** `timestamp`, `demand_mw` (`float64`), `temperature_c` (`float64`), `humidity_pct` (`int64`), `is_holiday` (`int64`). Full schema & policy are in [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).
- **Missing Intervals & Non-Stationarity:**
  - `52` missing `demand_mw` hours across `12` SCADA blackout blocks (`2–6h` each) are causally filled via anchor-scaled lag-24 imputation strictly for historical lag computation and **excluded** from accuracy metrics (`is_observed == True`).
  - Clean demand rises ~`4.9%` annually: `2023` mean `390.69 MW` (max `604.2 MW`) -> `2024` mean `409.65 MW` (max `631.6 MW`) -> `2025` mean `429.74 MW` (max `675.0 MW`).

---

## 5. Prerequisites (macOS)

- **Operating System:** macOS (`zsh` terminal; verified on macOS `26.7.3` x86_64)
- **Python:** Python `>= 3.9` (verified on Python `3.11.8`; `3.10–3.12` recommended)
- **Tools:** `python3`, `pip` (or optional [`uv`](https://docs.astral.sh/uv/)), and `git`

Core Python dependencies declared in [`pyproject.toml`](pyproject.toml):
`numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `pyarrow`, `matplotlib`, `statsmodels`, and `PyYAML` (with optional `[notebooks]` extras: `jupyter`, `nbformat`, `nbconvert`, `ipykernel`).

---

## 6. Installation

From the macOS terminal after cloning the repository:

```bash
git clone <your-repo-url> day-ahead-load-forecaster
cd day-ahead-load-forecaster
```

See Section 7 to create the virtual environment first, then install either:
- **Core + Editable Package (Recommended):** `pip install -e .`
- **With Jupyter Notebook Tooling:** `pip install -e ".[notebooks]"` (or `pip install -r requirements.txt && pip install -e .`)
- **Non-Editable Standard Install:** `pip install .` (works seamlessly when executed from the repository root or with `DAY_AHEAD_PROJECT_ROOT` set)

---

## 7. Environment Setup (Workflow A)

### Option 1 — Standard `python3` Virtual Environment
```bash
cd day-ahead-load-forecaster
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[notebooks]"
```

### Option 2 — Fast Setup Using `uv`
```bash
cd day-ahead-load-forecaster
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[notebooks]"
```

Verify the environment immediately:
```bash
python -m src.forecasting model-info
forecast-load --help
```

---

## 8. How to Run Each Phase (Workflows B–H)

Each phase executes reproducibly from the repository root (`source .venv/bin/activate` first):

| Workflow | Phase | Command (macOS Terminal) | Key Outputs Generated |
|---|---|---|---|
| **B** | Phase 01 — Dataset Validation & Cleaning | `python scripts/run_phase01_validation.py` | `data/processed/regional_demand_hourly_clean.parquet`, `reports/experiments/phase01_*.json` |
| **C** | Phase 02 — Exploratory Data Analysis | `python scripts/run_phase02_eda.py` | `reports/experiments/phase02_eda_summary.json`, `reports/figures/01..10_*.png` |
| **D** | Phase 03 — Baseline Forecasting | `python scripts/run_phase03_baselines.py` | `data/processed/phase03_baseline_predictions_2025.parquet`, `reports/experiments/phase03_*.csv`, `11..14_*.png` |
| **E** | Phase 04 — Feature Engineering | `python scripts/run_phase04_features.py` | `data/processed/engineered_features.parquet`, `models/phase04_train_scaler.joblib`, `15_feature_correlations.png` |
| **F₁** | Phase 05 — Expanding Time-Series CV | `python scripts/run_phase05_cv.py` | `data/processed/phase05_cv_predictions_2024.parquet`, `reports/experiments/phase05_*`, `16..17_*.png` |
| **F₂** | Phase 06 — GBDT Model Training (`7` models) | `python scripts/run_phase06_gbdt.py` | `models/phase06_*.joblib`, `data/processed/phase06_*.parquet`, `18..20_*.png` |
| **F₃** | Phase 07 — Hyperparameter Optimization | `python scripts/run_phase07_hpo.py` | `models/phase07_best_tuned_model.joblib`, `reports/experiments/phase07_*`, `21..22_*.png` |
| **H** | Phase 08 — Error Analysis | `python scripts/run_phase08_error_analysis.py` | `reports/experiments/phase08_*.csv`, `reports/figures/error_analysis/*.png` |
| **G** | Phase 09 — Final Holdout Evaluation | `python scripts/run_phase09_final_evaluation.py` | `data/processed/phase09_*.parquet`, `reports/experiments/phase09_*`, `reports/figures/final_evaluation/*.png` |

---

## 9. How to Train the Model

To retrain all candidate GBDT/Random Forest models (`2023–2024` training pool strictly isolated from `2025`) and re-run hyperparameter optimization:

```bash
# 1. Ensure validated clean data and engineered features are up to date
python scripts/run_phase01_validation.py
python scripts/run_phase04_features.py
python scripts/run_phase05_cv.py

# 2. Benchmark all 7 gradient-boosting & reference architectures on 2024 CV + fit on 2023–2024
python scripts/run_phase06_gbdt.py

# 3. Run deterministic hyperparameter search (27 configs x 6 folds) and save approved Trial #24 artifact
python scripts/run_phase07_hpo.py

# 4. Run unbiased one-time evaluation on the untouched 2025 holdout
python scripts/run_phase09_final_evaluation.py
```

Trained serialized artifacts are written to `models/` (with the approved deployment artifact configured in `configs/forecast_config.yaml` as `models/phase07_best_tuned_model.joblib`).

---

## 10. How to Generate Tomorrow's 24-Hour Forecast (Workflow I)

Use either `python -m src.forecasting` or the installed console script `forecast-load`:

```bash
# 1. Inspect the frozen approved model version, SHA-256 & parameters
python -m src.forecasting model-info

# 2. Validate historical telemetry coverage (requires >= 720 consecutive pre-issue hours)
python -m src.forecasting validate --date 2026-01-01

# 3. Generate the next 24 hourly predictions (00:00..23:00 Asia/Kolkata)
python -m src.forecasting predict --date 2026-01-01
# Or using the installed script entry point:
forecast-load predict --date 2026-01-01
```

**Supported CLI Flags (`predict`):**
- `--date YYYY-MM-DD` (required): Target calendar day to forecast.
- `--input <path.csv|.parquet>`: Override default history dataset (`data/raw/regional_demand_hourly.csv`).
- `--model <path.joblib>`: Override default model (`models/phase07_best_tuned_model.joblib`).
- `--output <dest.csv>`: Custom CSV output path.
- `--issue-hour <0..23>`: Forecast origin hour on `D-1` (default `23`).
- `--holiday` / `--holiday-dates YYYY-MM-DD,...`: Mark target date or extra dates as public holidays.
- `--log-file <path>` / `--quiet`: Control operational log file location or suppress stderr logs.

---

## 11. How to Execute Notebooks

All `7` notebooks can be browsed interactively or executed cleanly from top to bottom via command line (requires `[notebooks]` extras / `requirements.txt`):

### Batch Execute All 7 Notebooks in Chronological Order
```bash
for nb in \
    notebooks/01_data_validation.ipynb \
    notebooks/02_exploratory_data_analysis.ipynb \
    notebooks/03_baseline_forecasting.ipynb \
    notebooks/04_feature_engineering.ipynb \
    notebooks/05_time_series_validation.ipynb \
    notebooks/06_gradient_boosting.ipynb \
    notebooks/07_error_analysis.ipynb
do
    jupyter nbconvert --to notebook --execute --inplace "$nb" --ExecutePreprocessor.timeout=180
done
```

### Interactive Launch
```bash
jupyter lab notebooks/
```

---

## 12. How to Run Tests (Workflow J)

Run the full automated suite (`44` tests across ingestion, validation, EDA, causal baselines, feature leakage prevention, expanding CV, GBDT training, HPO reproducibility, error analysis, holdout evaluation, and production CLI integration):

```bash
python -m unittest discover -s tests -v
```

Run fast targeted production & leakage suites individually during development:
```bash
python -m unittest tests.test_production_forecasting tests.test_leakage_and_features -v
```

---

## 13. Where Predictions Are Saved

- **Operational 24-Hour Forecast CSVs:** `reports/forecasts/forecast_YYYY-MM-DD.csv` (`24` rows with timestamps, horizons `1..24`, causal level, predicted MW, holiday flag, and model version)
- **Operational Forecast Audit Metadata JSON:** `reports/forecasts/forecast_YYYY-MM-DD_metadata.json`
- **Operational Pipeline Logs:** `reports/logs/forecasting.log`
- **Validation & Test Out-of-Sample Predictions:** `data/processed/` (`phase03_baseline_predictions_2025.parquet`, `phase05_cv_predictions_2024.parquet`, `phase06_cv_predictions_2024.parquet`, `phase07_tuned_cv_predictions_2024.parquet`, `phase09_final_test_predictions_2025.parquet`)

---

## 14. Where Reports and Figures Are Saved

- **Analytical Reports (`*.md`):** `reports/` (`validation_report.md`, `eda_report.md`, `baseline_report.md`, `feature_documentation.md`, `optimization_report.md`, `error_analysis.md`, `failure_case_studies.md`, `model_limitations.md`, `final_model_report.md`, `production_implementation_report.md`, `final_project_audit.md`)
- **Structured Experiment Metrics (`*.csv`, `*.json`):** `reports/experiments/`
- **Visualizations (`34` PNG charts):** `reports/figures/` (with subdirectories `reports/figures/error_analysis/` and `reports/figures/final_evaluation/`)
- **Trained Model Artifacts (`*.joblib`) & Clean Parquets:** `models/` and `data/processed/`

---

## 15. Actual Verified Model Results

Evaluated strictly on genuinely observed hourly targets (`8,774` hours in `2024` Expanding CV; `8,745` hours across `365` days in untouched `2025` Holdout):

| Model | `2024` CV MAE (MW) | `2025` Test MAE (MW) | `2025` Test RMSE (MW) | `2025` WAPE (%) | `2025` MBE (MW) | `2025` $R^2$ | Gain vs. Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tuned_gbr_trial24` (Approved)** | **`11.554`** | **`11.874`** | `15.346` | **`2.763%`** | `-3.018` | `0.9726` | **`+22.96%`** |
| `ridge_raw_mw` (Full `23-24` linear) | `14.840` | `11.891` | **`15.108`** | `2.767%` | `+2.643` | **`0.9734`** | `+22.85%` |
| `gbr_exact_global_ratio` | `11.774` | `12.001` | `15.472` | `2.793%` | `-2.284` | `0.9722` | `+22.13%` |
| `hgbr_global_ratio_l1` | `11.854` | `12.005` | `15.565` | `2.794%` | `-1.878` | `0.9718` | `+22.11%` |
| `hgbr_global_ratio_l2` | `11.608` | `12.071` | `15.675` | `2.809%` | `-3.049` | `0.9714` | `+21.68%` |
| `ridge_ratio` | `15.404` | `12.108` | `15.369` | `2.818%` | `+3.126` | `0.9725` | `+21.44%` |
| `hgbr_global_raw_mw` (No ratio norm) | `11.855` | `12.431` | `16.279` | `2.893%` | `-3.993` | `0.9692` | `+19.34%` |
| `seasonal_naive_daytype` (Best Baseline) | `15.527` | `15.412` | `20.416` | `3.587%` | `-0.368` | `0.9515` | `0.00%` |
| `prev_day_same_hour` | `16.672` | `17.576` | `22.725` | `4.090%` | `-0.093` | `0.9399` | `-14.04%` |
| `naive_persistence` (`D-1 23:00` flat) | — | `73.010` | `88.548` | `16.989%` | `-20.429` | `0.0878` | `-373.72%` |

- **Daily Stability (`365` Test Days):** Median daily MAE **`10.599 MW`** (`76.71%` days `<= 15 MW`, `92.05%` days `<= 20 MW`); exact peak-hour match **`84.11%`** (`99.73%` within `±1h`).
- **Peak Extrapolation (`> 631.6 MW`, `36` unseen hours up to `675.0 MW`):** `tuned_gbr_trial24` achieves `26.077 MW` MAE vs. **`49.738 MW`** ceiling underprediction for unnormalized `hgbr_global_raw_mw`.
- **Explainability Highlights:** `5` causal relative load-ratio features contribute `+67.636 MW` group permutation importance in `2025`, whereas static `D-1` weather contributes `+0.660 MW`.

---

## 16. Limitations

- **Missing Day-$D$ Weather Forecasts:** Without operational NWP temperature/humidity forecasts, sudden convective storms and heatwaves (`|ΔT| >= 1.5°C`) explain **`58.09%`** of severe errors (`|err| >= 40 MW`), exemplified by `2024-07-05` (`35.48 MW` daily MAE, `+70.35 MW` max error).
- **Point Forecasts Only:** The approved `GradientBoostingRegressor` outputs deterministic conditional means without calibrated prediction intervals (`P10`/`P50`/`P90`).
- **Holiday Transition & Ramp Lag:** `Day-After-Holiday` transitions exhibit systematic underprediction bias (`-13.51 MW` MBE in `2025`), and multi-year trend growth (`~4.9%/yr`) contributes mild negative bias (`-3.018 MW` MBE in `2025`).
- **Strict History Cutoff Requirement:** CLI predictions require an unbroken contiguous `720`-hour (`30`-day) historical window ending cleanly at `(D - 1, issue_hour)`. Detailed pre-deployment prerequisites are documented in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) and [`reports/final_project_audit.md`](reports/final_project_audit.md).

---

## Technical Documentation Index

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- [docs/RESULTS.md](docs/RESULTS.md)
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- [docs/WEB_APP_AND_DEPLOYMENT.md](docs/WEB_APP_AND_DEPLOYMENT.md) — FastAPI + React/Vite local launch, REST API contracts & Vercel/Render deployment
- [reports/final_project_audit.md](reports/final_project_audit.md)

### Web Application Quick Start (FastAPI + React)
```bash
# Terminal 1 — Start FastAPI backend (port 8000, OpenAPI at /docs)
source .venv/bin/activate
pip install -e . -r backend/requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Start React/Vite frontend (port 5173)
cd frontend && npm install && npm run dev
```
