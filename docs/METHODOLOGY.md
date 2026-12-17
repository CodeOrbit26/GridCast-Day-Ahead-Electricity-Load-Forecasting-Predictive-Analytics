# Methodology — Day-Ahead Electricity Load Forecasting

## 1. Forecasting Problem Definition
- **Task:** At forecast origin $t_{\text{issue}} = (D - 1\text{ day}, 23{:}00\text{ IST})$, issue a complete vector of **24 hourly electricity demand forecasts** $\hat{y}_{D, 00}, \dots, \hat{y}_{D, 23}$ for the next calendar day $D$.
- **Strict Operational Constraint:** Features at $(D, h)$ may access:
  1. Deterministic future calendar flags (`hour`, `day_of_week`, `is_holiday`, `prev_day_is_holiday`, `next_day_is_holiday`, cyclical Fourier transforms).
  2. Observed electricity demand and weather telemetry **strictly at timestamps $\le t_{\text{issue}}$**.
- **Blocked Variables:** Actual day-$D$ demand, intra-day lags $1..23\text{h}$ relative to hour $h > \text{issue\_hour}$, and **realized day-$D$ weather** (`temperature_c`, `humidity_pct`) are explicitly excluded because no numerical weather prediction (NWP) forecast feed exists in `data/raw/regional_demand_hourly.csv`.

---

## 2. Data Validation & Causal Imputation
1. **Timestamp Integrity:** Verify continuous `1h` frequency over `Asia/Kolkata` (`UTC+05:30`, zero DST anomalies, zero duplicate timestamps, strictly monotonic index).
2. **Domain Constraints:** Enforce `0 < demand_mw <= 2000 MW`, `-10 <= temperature_c <= 55 °C`, `0 <= humidity_pct <= 100`, `is_holiday in {0, 1}`. Extreme statistical spikes are **flagged, never deleted**.
3. **Causal Level-Scaled Imputation:** Rather than bidirectional linear interpolation (which leaks post-gap demand into missing intervals and yielded `26.56 MW` MAE on 300 simulated 4h gaps), missing blocks (`52 / 26,304` hours across `12` SCADA gaps) are filled causally as:
   $$\tilde{y}_t = y_{t-24} \times \frac{y_{\text{gap\_start}-1}}{y_{\text{gap\_start}-25}}$$
   achieving `10.09 MW` simulation MAE (`vs. 51.81 MW` forward-fill). All evaluation metrics strictly exclude imputed timestamps via `is_observed`.

---

## 3. Feature Engineering & Target Normalization (`63` Features)
- **Warmup:** First `720h` (`30` days) dropped cleanly (`2023-01-01..2023-01-30`), leaving `25,584` leakage-free rows (`16,824` train/CV `2023-01-31..2024-12-31`; `8,760` test `2025-01-01..2025-12-31`).
- **Four Operational Families:**
  1. `A_Calendar` (`14` cols): `hour`, `day_of_week`, `day_of_month`, `month`, `day_of_year`, `is_weekend`, `is_holiday`, `prev_day_is_holiday`, `next_day_is_holiday`, season indicators, `forecast_horizon_h`.
  2. `C_Cyclical` (`8` cols): sine/cosine encodings of hour, weekday, month, day-of-year.
  3. `B_Historical_Load` (`25` cols): causal same-hour lags (`24h`, `48h`, `72h`, `168h`, `336h`, `4wk avg`, `latest_same_daytype`), rolling issue-window stats (`roll24` / `roll168` mean/std/min/max, `roll30d_peak`, expanding peak), and **level-normalized relative shape ratios** (`load_lag / load_issue_roll24_mean_mw`).
  4. `D_External_Weather` (`15` cols): pre-issue `temperature_c`, `humidity_pct`, cooling/heating degree-hour proxies (`CDH` base `26°C`, `HDD` base `14°C`), and `temp_x_humidity` strictly `<= t_issue`.
- **Scaling:** `TrainOnlyFeatureScaler` (`StandardScaler` on `54` continuous features) fitted solely inside training folds for linear Ridge baselines; tree models operate directly on unscaled numeric features.

---

## 4. Chronological Validation & Hyperparameter Optimization
- **Why Custom Splitting (`DayAheadExpandingCV`):** Replaces sample-count `TimeSeriesSplit` so every fold aligns to `00:00..23:00` day boundaries, enforces pre-issue gaps (`gap_hours = 11h` if `issue_hour = 12`), and evaluates across **`6` seasonal 2-month blocks of `2024`** (`8,784` rows / `8,774` observed), leaving **`2025` untouched**.
- **Algorithm Selection:** Native `scikit-learn` `HistGradientBoostingRegressor`, `GradientBoostingRegressor`, and `RandomForestRegressor` were evaluated against Ridge linear and 5 statistical baselines without adding redundant external binary packages (`xgboost`/`lightgbm`/`catboost`).
- **HPO Method:** Deterministic `ParameterSampler` randomized search (`random_state = 42`, `27` configs × `6` folds = `162` CV fits) optimizing reconstructed pooled MW MAE with `early_stopping = False` (preventing internal random 10% holdout splits once fold sample sizes exceed `10,000`).

---

## 5. Final Unbiased Evaluation & Explainability Protocol
- Configuration (`Trial #24`) was frozen post-Phase 07 and fit once on `2023-01-31`–`2024-12-31` observed rows.
- Evaluated once on `2025` (`8,745` observed hours across `365` days) across all `24` horizons, months, seasons, peak/low quantiles, daily peak magnitude/timing, and record exceedances (`> 631.6 MW`).
- **Explainability:** As `shap` is not present in the environment, model behavior is explained via tree impurity importances, out-of-sample MW-scale individual & correlated-group permutation importance (`n_repeats=5`), seasonal rank correlation (`Spearman rho`), and 2D partial dependence interaction grids.
