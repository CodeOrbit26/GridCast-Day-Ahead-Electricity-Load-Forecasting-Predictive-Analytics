# Architecture Specification — Day-Ahead Electricity Load Forecaster

## 1. Design Philosophy
1. **Strict Production-Research Separation:** Reusable core pipelines live under `src/{data,features,models,evaluation,forecasting,utils}`, configured via `configs/forecast_config.yaml`, orchestrated reproducibly via CLI modules (`python -m src.forecasting`, `scripts/run_phase*.py`) and executed notebooks (`notebooks/01..07`), verified by `tests/`, and audited across `data/processed/`, `models/`, `reports/experiments/`, and `reports/figures/`.
2. **Causal Isolation at Every Stage:** Every operation from missing-value cleaning to feature normalization, cross-validation, evaluation, and CLI inference enforces chronological partitioning and the `D-1` forecast origin cutoff (`issue_hour = 23:00` default).
3. **Target Non-Stationarity Framing:** Regional demand rises `~4.8–4.9%` per year (`604.2 MW -> 631.6 MW -> 675.0 MW`). Predicting a normalized causal ratio $r_t = y_t / L_{\text{causal}, D-1}$ (`load_issue_roll24_mean_mw`) and reconstructing $\hat{y}_t = \hat{r}_t \times L_{\text{causal}, D-1}$ avoids tree-leaf ceiling clipping on unseen peak growth.
4. **Minimal Core Dependency Surface:** Core runtime (`pyproject.toml`) requires only `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `pyarrow`, `matplotlib`, `statsmodels`, and `PyYAML`.

---

## 2. End-to-End Architecture Diagram

```text
data/raw/regional_demand_hourly.csv (immutable, SHA-256 verified)
   │
   ├─► src/data/ingestion.py       (CSV parsing, Asia/Kolkata localization, SHA-256 provenance)
   ├─► src/data/validation.py      (1h continuity, duplicate/DST checks, causal lag-24 imputation)
   │
   ├─► src/features/{calendar,historical_load,weather,pipeline,registry}.py
   │     └─► 63 strictly pre-issue features; 3 realized day-D future cols hard-blocked
   │
   ├─► src/utils/splitting.py      (Chronological 2023-24 vs 2025 + 6-fold DayAheadExpandingCV)
   │
   ├─► Modeling & Benchmarking
   │     ├─ src/models/baselines.py      (Persistence, lag-24h, lag-168h, seasonal-naive daytype, 4wk avg)
   │     ├─ src/evaluation/validation_cv.py (Ridge linear raw MW & ratio benchmarks across expanding folds)
   │     ├─ src/models/estimators.py     (Global pooled, 24 per-horizon, direct 24-output GBDTs + RF)
   │     ├─ src/models/training.py       (2024 CV comparison, fitting on 2023-2024 observed rows)
   │     └─ src/models/tuning.py         (Deterministic ParameterSampler HPO optimizing reconstructed MW MAE)
   │
   ├─► Diagnostics & Evaluation
   │     ├─ src/evaluation/metrics.py          (MAE, RMSE, MAPE, WAPE, sMAPE, MBE, R2 on observed targets)
   │     ├─ src/evaluation/error_analysis.py   (2024 OOF failure attribution, case studies, residual autocorrelations)
   │     └─ src/evaluation/final_evaluation.py (One-time frozen 2025 holdout + permutation/group/seasonal explainability)
   │
   └─► Production Application
         ├─ src/forecasting/pipeline.py (Ingestion, validation, feature guard, model load, CSV/JSON/log)
         └─ src/forecasting/__main__.py (CLI: `python -m src.forecasting predict --date YYYY-MM-DD`)
```

---

## 3. Repository Layout

- `configs/` — `forecast_config.yaml` (paths, bounds, timezone, cutoffs, approved model artifact & seed)
- `data/` — `raw/regional_demand_hourly.csv`, `processed/*.parquet` & `.csv`, `external/README.md`
- `notebooks/` — Executed end-to-end research & diagnostic notebooks (`01_data_validation.ipynb` .. `07_error_analysis.ipynb`)
- `src/` — `config.py`, `data/` (`ingestion.py`, `validation.py`, `eda.py`), `features/` (`registry.py`, `calendar.py`, `historical_load.py`, `weather.py`, `pipeline.py`), `models/` (`baselines.py`, `estimators.py`, `training.py`, `tuning.py`), `evaluation/` (`metrics.py`, `validation_cv.py`, `error_analysis.py`, `final_evaluation.py`), `forecasting/` (`pipeline.py`, `__main__.py`), `utils/` (`splitting.py`, `logging_utils.py`, `visualization.py`)
- `models/` — Serialized model & scaler `.joblib` artifacts (`phase04_train_scaler.joblib`, `phase06_*.joblib`, `phase07_best_tuned_model.joblib`)
- `reports/` — Narrative phase reports (`*.md`), `experiments/` (`*.csv`, `*.json`), `figures/` (all diagnostic charts), `forecasts/` & `logs/`
- `scripts/` — Reproducible CLI drivers `run_phase01_validation.py` through `run_phase09_final_evaluation.py`
- `tests/` — Automated verification suite across all implementation phases
- `docs/` — Technical review specifications (`ARCHITECTURE.md`, `DATA_DICTIONARY.md`, `METHODOLOGY.md`, `EXPERIMENTS.md`, `RESULTS.md`, `LIMITATIONS.md`)
