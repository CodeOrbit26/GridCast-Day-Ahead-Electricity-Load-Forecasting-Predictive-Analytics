# Feature Engineering Documentation — Phase 04

**Pipeline Modules:** [src/features/](../src/features/) (`registry.py`, `calendar.py`, `historical_load.py`, `weather.py`, `pipeline.py`)
**Engineered Dataset:** `data/processed/engineered_features.parquet` (and `.csv`)
**Feature Count:** `63` leakage-safe model features (`3` blocked future-leakage variables explicitly excluded)
**Row Count & Splits (`issue_hour = D-1 23:00`):**
- Total clean rows: `26,304` -> `720` warmup rows dropped (`2023-01-01` to `2023-01-30 23:00` for 30-day rolling peak lookback) -> **`25,584` complete engineered rows (`0` NaNs)**.
- **Train Split (`2023-01-31` – `2024-12-31`):** `16,824` rows (`16,787` observed non-imputed target hours).
- **Holdout Test Split (`2025-01-01` – `2025-12-31`):** `8,760` rows (`8,745` observed non-imputed target hours).

---

## 1. Strict Day-Ahead Causality & Leakage Safeguards

When forecasting all `24` hourly electricity demands (`00:00` to `23:00`) of target calendar day $D$ at forecast origin $t_{\text{issue}} = (D - 1\text{ day},\ \text{issue\_hour})$:

1. **No Future Target Values:** Zero `demand_mw` values from day $D$ (or any hour $> t_{\text{issue}}$ on $D-1$) are permitted. Target-relative `y(t - 1h)` (`lag_1`) is explicitly banned because for horizons $+2\text{h}\dots+24\text{h}$ (`01:00..23:00`) it reads future day-$D$ actuals.
2. **Issue-Anchored Rolling Windows:** All rolling means, standard deviations, minimums, maximums, and historical peaks are computed exclusively on `[t_issue - W + 1h, t_issue]` and never roll forward into day $D$.
3. **No Realized Future Weather Leakage:** `temperature_c(D, h)` and `humidity_pct(D, h)` in `data/raw/regional_demand_hourly.csv` are *realized observations*, not NWP forecasts issued on $D-1$. Therefore, **zero day-$D$ weather columns are included** in the engineered feature matrix. External weather features strictly use pre-issue observations $\le t_{\text{issue}}$.
4. **Training-Only Fitted Scaler:** `TrainOnlyFeatureScaler` (`models/phase04_train_scaler.joblib`) fits `StandardScaler` exclusively on the `54` continuous training features (`2023-01-31` to `2024-12-31`), leaving `2025` untouched.

---

## 2. Feature Families & Analytical Purpose

### Family A — Calendar Features (`15` features, `FUTURE_KNOWN_DETERMINISTIC`)
Deterministic properties of the target timestamp and known public-holiday calendar:
- **Discrete time indices:** `hour`, `day_of_week`, `day_of_month`, `month`, `day_of_year`, `forecast_horizon_h` (`(target_ts - issue_ts)` in hours).
  - *Purpose:* Enable tree models to partition discrete diurnal load regimes, weekday/weekend schedules, monthly agricultural pumping shifts, and forecast lead distance.
- **Weekend & Holiday Transitions:** `is_weekend`, `is_holiday`, `prev_day_is_holiday`, `next_day_is_holiday`.
  - *Purpose:* Capture the `-8.99%` holiday load reduction while equipping models with `prev_day_is_holiday` so post-holiday recovery days do not inherit depressed holiday demand from `load_prev_day_same_hour_mw`.
- **Seasonal Indicators:** `season_code` plus one-hot indicators `is_season_winter`, `is_season_summer`, `is_season_monsoon`, `is_season_post_monsoon`.
  - *Purpose:* Distinguish Gwalior's distinct winter irrigation vs. summer cooling vs. monsoon regimes.

### Family B — Historical Load Features (`25` features, `HISTORICAL_OBSERVED_PRE_ISSUE`)
All demand variables strictly observed at or prior to $t_{\text{issue}}$:
- **Issue-Origin Persistence (Operational Equivalent of Previous-Hour Load):** `load_at_issue_mw` ($y(t_{\text{issue}})$), `load_issue_minus_1h_mw`, `load_issue_1h_change_mw`.
  - *Purpose:* Provides the exact previous-hour load for target `00:00` (when `issue_hour=23`) and immediate pre-midnight trajectory without leaking future hours of day $D$.
- **Same-Hour & Multi-Day Lags:** `load_prev_day_same_hour_mw` (latest $\le t_{\text{issue}}$, i.e., `lag 24h` at `issue_hour=23`), `load_lag_48h_mw`, `load_lag_72h_mw`, `load_prev_week_same_hour_mw` (`168h`), `load_lag_336h_mw` (`336h`), `load_same_hour_4wk_mean_mw`, `load_latest_same_daytype_mw` (most recent matching complete `Weekday`/`Saturday`/`Sunday`/`Holiday` day).
  - *Purpose:* Exploit the `0.953–0.968` seasonal autocorrelations found in Phase 02 and carry our strongest Phase 03 day-type baseline directly into ML models.
- **Issue-Anchored Rolling Statistics & Historical Peaks:** `load_issue_roll24_{mean,std,min,max}_mw`, `load_issue_roll168_{mean,std,min,max}_mw`, `load_issue_roll30d_peak_mw`, `load_hist_expanding_peak_mw`.
  - *Purpose:* Quantify recent daily/weekly base level, volatility, and historical peak ceilings strictly up to $t_{\text{issue}}$.
- **Level-Normalized Relative Shape Ratios:** `rel_load_at_issue`, `rel_load_prev_day_same_hour`, `rel_load_lag_48h`, `rel_load_prev_week_same_hour`, `rel_load_latest_same_daytype` (each divided by `load_issue_roll24_mean_mw`).
  - *Purpose:* Express diurnal shape as dimensionless ratios to recent causal level so gradient-boosted trees extrapolate seamlessly across the `+4.9%/yr` growth trend.

### Family C — Cyclical Features (`8` features, `FUTURE_KNOWN_DETERMINISTIC`)
- `hour_sin`, `hour_cos` (period `24`), `dow_sin`, `dow_cos` (period `7`), `month_sin`, `month_cos` (period `12`), `doy_sin`, `doy_cos` (period `365.25`).
  - *Purpose:* Preserve wrap-around continuity between `23:00` and `00:00`, `Sunday` and `Monday`, and `December` and `January` for smooth/linear models and additive splits.

### Family D — External Weather Features (`15` features, `HISTORICAL_OBSERVED_PRE_ISSUE`)
Strictly pre-issue weather observations leveraging multi-day meteorological persistence (`AR(1) phi = 0.85`):
- **Pre-Issue Ambient Conditions & Lags:** `temp_at_issue_c`, `humidity_at_issue_pct`, `temp_prev_day_same_hour_c`, `humidity_prev_day_same_hour_pct`, `temp_lag_168h_c`.
- **Recent Thermal Regime & Momentum:** `temp_issue_roll24_mean_c`, `temp_issue_roll24_max_c`, `temp_issue_roll24_min_c`, `temp_issue_roll24_range_c`, `temp_issue_24h_delta_c`, `humidity_issue_roll24_mean_pct`.
- **Non-Linear Thermal Stress Proxies:** `cdh_prev_day_same_hour` ($\max(T - 26, 0)$), `hdd_prev_day_same_hour` ($\max(14 - T, 0)$), `cdh_issue_roll24_mean`, `cdh_x_humidity_prev_day`.
  - *Purpose:* Represent non-linear cooling/heating thresholds identified in Phase 02 without using future realized weather observations.

---

## 3. Feature Correlation Analysis (Training Set Only: `2023-01-31` – `2024-12-31`, `N = 16,787` Observed Hours)

![Feature Correlations](figures/15_feature_correlations.png)

### Key Correlation Findings
1. **Top Predictors of Raw Demand (`demand_mw`):**
   - `load_latest_same_daytype_mw` (`r = +0.9718`, Spearman `+0.9624`)
   - `load_prev_day_same_hour_mw` (`r = +0.9687`, Spearman `+0.9568`)
   - `load_lag_48h_mw` (`r = +0.9591`), `load_lag_72h_mw` (`r = +0.9587`), `load_prev_week_same_hour_mw` (`r = +0.9577`)
2. **Top Predictors of Normalized Ratio Target (`y / load_issue_roll24_mean_mw`):**
   - `rel_load_latest_same_daytype` (`r = +0.9622`, Spearman `+0.9441`)
   - `rel_load_prev_day_same_hour` (`r = +0.9569`, Spearman `+0.9236`)
   - `rel_load_lag_48h` (`r = +0.9463`), `rel_load_prev_week_same_hour` (`r = +0.9436`)
   - `hour` / `forecast_horizon_h` (`r = +0.666`), `hour_sin` (`r = -0.552`), `cdh_prev_day_same_hour` (`r = +0.395`).
3. **Collinearity Structure:** `77` feature pairs exhibit `|r| >= 0.90` on training data (for instance `hour` vs `forecast_horizon_h` under fixed `issue_hour=23`, `month` vs `day_of_year` [`0.9962`], and overlapping rolling demand/temperature levels). Tree ensembles handle collinearity cleanly, while linear models will require L2 regularization (`Ridge`) or collinearity-aware selection.
