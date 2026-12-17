# Model Limitations Report — Phase 08 (`2024` CV Audit)

**System Audited:** `Trial #24` (`GradientBoostingRegressor`, Ratio Target `y / load_issue_roll24_mean_mw`)  
**Purpose:** Document every structural, informational, statistical, and data-quality boundary identified in `2024` expanding cross-validation before unlocking final `2025` holdout evaluation.

---

## 1. Missing Operational Information (Largest Single Failure Source)
- **No Day-Ahead Weather Forecast Feed:** Under strict leakage prevention, `Trial #24` has zero access to day-$D$ temperature, humidity, rainfall, wind speed, or solar irradiance. It observes only `D-1` meteorological features (`temp_at_issue_c`, `temp_issue_roll24_mean_c`, etc.).
- **Quantified Impact:**
  - Unpredicted weather shocks (`|T_D - T_{D-1}| >= 1.5°C`) account for **`58.09%` (`79 / 136`)** of all severe hourly misses (`|error| >= 40 MW`) and **`46.73%` (`229 / 490`)** of misses `>= 30 MW`.
  - MAE increases monotonically from **`10.94 MW`** on meteorologically calm days (`|ΔT| <= 1.0°C`) to **`13.09 MW`** (`MBE = +4.30 MW`) under `<= -2.5°C` sudden cooling and **`17.18 MW`** (`MBE = -12.63 MW`) under `> +2.5°C` sudden warming.
- **No Non-Meteorological Grid Metadata:** Zero information on scheduled maintenance, feeder load transfers, agricultural electricity supply roster changes, or industrial production schedules. `52 / 136` severe errors `>= 40 MW` (`38.2%`) occur on regular non-holiday hours with `|T_D - T_{D-1}| < 1.5°C`, establishing an exogenous operational floor (`7.35%` wholly unexplained at `>= 40 MW`; `20.82%` at `>= 30 MW` after accounting for `>= P95` load jumps and peak hours).

---

## 2. Feature & Structural Model Limitations
- **92.45% Reliance on Historical Load Ratios (`load_issue_roll24_mean_mw` Anchoring):**
  - Inspecting `phase07_best_tuned_model.joblib` reveals four ratio features absorb **`92.45%`** of impurity reduction: `rel_load_prev_day_same_hour` (`0.4118`), `rel_load_latest_same_daytype` (`0.3063`), `rel_load_lag_48h` (`0.1158`), and `rel_load_prev_week_same_hour` (`0.0907`).
  - All `15` pre-issue weather features combined carry **`< 0.7%`** split importance because `D-1` temperature predicts yesterday's already-realized `load_issue_roll24_mean_mw` better than day-$D$'s ratio.
  - Because `pred_mw = pred_ratio * load_issue_roll24_mean_mw`, any sudden `>= P95` `24h` regime jump (`|y_t - y_{t-24}| >= 43.6 MW`, `n=441h`) multiplies errors more than `2×`: **`25.05 MW` MAE** (`5.44%` WAPE) vs **`10.84 MW`** on normal days (`2.66%` WAPE), with **`r = 0.445`** correlation between `abs_error_mw` and `|24h jump|`.
- **Single Binary Holiday Indicator (`is_holiday`, `0.32%` importance):**
  - Treats diverse national, regional, and commercial holidays identically (~9% average discount), over-forecasting major festivals (`2024-03-25` Holi `+22.08 MW` MBE; `2024-10-12` Dussehra `+21.64 MW` MBE) while under-predicting minor holidays (`2024-04-11` `-4.71 MW` MBE).
  - Fails to prevent `Day-After-Holiday` drag (`MAE = 14.06 MW`, `MBE = -6.07 MW`, e.g., `2024-03-26` `-20.93 MW` MBE, `2024-11-01` `-17.49 MW` MBE) because `load_issue_roll24_mean_mw` sits at the prior day's depressed holiday mean.
- **Same-Daytype Saturation on Unusual Weekends:**
  - High weight on `rel_load_latest_same_daytype` (`30.62%`) causes anomalous Saturdays (`2024-06-08`) to copy prior-week Saturdays (`375.34 MW` vs `2024-06-01 = 374.83 MW`) rather than reflecting sustained `D-1` Friday heat (`395.03 MW`).

---

## 3. Systematic Model Bias & Tail Compression
- **Overall Negative Bias (`MBE = -2.314 MW`):** Mean residuals are persistently slightly negative (`median = -1.810 MW`), driven by multi-factor asymmetry:
  1. **Extreme Peak Under-Forecasting (`>= P95 = 540.4 MW`):** `MAE` jumps from `7.04 MW` (`Low <= P10`, `MBE = +0.25 MW`) to **`19.24 MW`** at `Extreme Peak` with **`MBE = -16.46 MW`** (`-11.04 MW` at `High Peak P90–P95`). Tree-leaf averaging under `squared_error` compresses high peak-to-mean ratio predictions downward.
  2. **Diurnal Peak Latency & Magnitude (`18:00–22:00`, Horizons `h = 19..22`):** Errors more than double from overnight troughs (`h = 3 / 02:00`: `MAE = 7.33 MW`, `MBE = +0.44 MW`) to evening peak **`h = 20 / 19:00` (`MAE = 16.67 MW`, `RMSE = 20.79 MW`, `MBE = -6.64 MW`, `Max = 69.12 MW`)**.
  3. **Peak Extrapolation Limit (`actual > hist_expanding_peak_mw`):** Although normalizing by causal rolling mean dramatically outperforms raw-MW GBDT (`11.554 MW` vs `11.908 MW` overall CV, and `40.31 MW` vs `48.67 MW` on the `3` hours exceeding prior historical peak), extreme unprecedented winter highs (`2024-12` `631.6 MW`) still incur **`-40.31 MW` MBE** (worse than `naive = 28.90 MW`).

---

## 4. Insufficient Historical Context & Distribution Shift
- **Early-Year Sample Scarcity (Fold 1):** After losing January `2023` (`01-01..01-30`) to `30`-day lag/peak warmup, Fold 1 (`Jan–Feb 2024`) trains without full prior winter coverage (`2024` Jan grew `+6.10%` YoY `451.19 -> 478.73 MW`, inflating Fold 1 `Raw-MW HistGBR` error to `12.31 MW` vs `11.49 MW` for causal ratio).
- **Non-Stationary Annual Growth (`+1.61%` to `+6.91%` YoY):** Every month in `2024` grew over `2023` (annualizing peak expansion from `580+ MW` toward `631.6 MW` in Dec `2024`), causing older pooled `2023` training ratios and `MBE = -3.61 MW` bias in Fold 6 (`Nov–Dec 2024`, highest fold MAE = **`12.76 MW`**).
- **Small Holiday Sample Size:** Only `8` holiday dates (`192` hours) occur per year, giving any gradient-boosted model very sparse statistical support to differentiate individual festivals or seasonal holiday elasticities.

---

## 5. Data-Quality Propagation (`Phase 01` Gaps) & Operational Timing
- **Causal Imputation Spillover (`2024-11-20`):** Even though the `10` imputed hours (`demand_mw_raw = NaN`) inside `2024` are properly excluded from metric evaluation (`n=8,774` observed evaluated), their causally filled values persist inside `D+1` features (`load_prev_day_same_hour_mw`, `load_issue_roll24_mean_mw`).
  - Hours directly following a `D-1` imputed hour (`prev_day_imputed == True`, `n=10h`) suffer **`16.98 MW` MAE (`+47.0%` degradation)** and **`-6.51 MW` MBE**; the full day following the `2024-11-19` `3`-hour afternoon gap (`2024-11-20`) failed at **`26.56 MW` MAE**.
- **Day-Ahead Lockout & Residual Persistence (`lag_1h r = 0.8131`):** Because predictions are issued at `D-1 23:00` simultaneously for all `24` future hours, no intra-day telemetry correction is possible if morning demand diverges (`lag_1h = 0.8131`, `lag_2h = 0.7120`, `lag_3h = 0.6164`), whereas errors across day boundaries reset cleanly (`lag_24h = -0.0471`).
- **Operational Cutoff Trade-Off:** Note that under real-world day-ahead market gate closure (`issue_hour=12`, verified in Phase 05 CV where horizons extend to `h=12..35` and hours `13..23` of `D-1` are unobserved), live error will exceed this `issue_hour=23` upper bound unless intra-day `D-1` estimation is modeled separately.

---

## 6. Actionable Mitigations Prioritized (Without Modifying Holdout Criteria)
1. **Highest ROI (External Data):** Integrate genuine day-ahead NWP weather forecasts (`temp_forecast_d`, `humidity_forecast_d`, `precip_prob_d`) -> addresses **`58.1%`** of `>= 40 MW` severe errors (`2024-07-05`, `07-18`, `09-05`, `07-14`).
2. **Holiday & Rebound Representation (Feature Redesign):** Replace single binary `is_holiday` with holiday tier/type (`major_festival`, `national_holiday`, `observed_weekend_adj`), anchor `Day-After-Holiday` baseline level on `D-2`/`D-7` non-holiday median rather than `D-1` holiday mean, and add explicit interaction `(prev_day_is_holiday * load_same_hour_4wk_mean_mw)`.
3. **Recency Weighting / Sample Weights:** Apply monotonic exponential decay sample weights across years (`2024` > `2023`) to curb `-2.31 MW` growth lag and Fold 6 peak under-forecasting.
4. **Probabilistic Uncertainty Intervals (`P10 / P50 / P90`):** Train quantile GBDT intervals conditioned on `|hour|` and recent `24h` volatility so operators receive calibrated peak risk bands (`±41 MW` at `18:00–21:00` `P95`!).
