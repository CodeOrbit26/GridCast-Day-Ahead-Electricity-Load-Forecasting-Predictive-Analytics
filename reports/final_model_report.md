# Final Model Report — Phase 09 (`2025` Unseen Holdout Evaluation)

**Research Question:** *"How accurately can we forecast tomorrow's hourly demand, and when do we fail?"*  
**Evaluation Status:** **One-time unbiased evaluation on previously untouched chronological `2025` holdout** (`model`, features, and hyperparameters strictly frozen after Phase 07 `2024` CV).  
**Primary Visualizations:** `reports/figures/final_evaluation/` (`01_...png` through `05_...png`)

---

## 1. Dataset Details
- **Source Dataset:** `data/raw/regional_demand_hourly.csv` (`Asia/Kolkata` `UTC+05:30`, zero DST transitions, strictly uniform `1h` grid over `2023-01-01 00:00:00` to `2025-12-31 23:00:00`, `26,304` total hours).
- **Target Variable (`demand_mw`):** Regional hourly electricity demand (`MW`), ranging from `169.4 MW` to `675.0 MW` (`52` missing hours across `12` multi-hour telemetry blocks filled causally for lag safety and strictly excluded from all evaluation metrics).
- **Non-Stationary Annual Growth & Peak Shift:**
  - `2023` (`8,733` obs): mean `390.83 MW`, max `604.2 MW`
  - `2024` (`8,774` obs): mean `409.67 MW` (`+4.82%`), max `631.6 MW`
  - `2025` (`8,745` obs): mean **`429.73 MW` (`+4.90%`)**, max **`675.0 MW`** (`36` hours exceed the entire `2023–2024` historical maximum `631.6 MW`)
- **Chronological Partition After `720h` Lag Warmup (`25,584` engineered rows, `63` leakage-safe features):**
  - **Permitted Train/CV Pool (`2023-01-31 00:00`–`2024-12-31 23:00`):** `16,824` rows (`16,787` observed, `37` imputed).
  - **Untouched Test Holdout (`2025-01-01 00:00`–`2025-12-31 23:00`):** `8,760` hours across `365` calendar days (`8,745` observed evaluated; `15` imputed excluded).

---

## 2. Evaluation Methodology & Frozen Model Configuration
- **Operational Forecast Formulation:** For every test day $D \in \{1..365\}$ of `2025`, all `24` hourly demands (`00:00..23:00`, horizons $h=1..24$) are predicted simultaneously using only strictly causal information available at `D-1 23:00` (`DEFAULT_ISSUE_HOUR = 23`). Day-$D$ realized temperature/humidity and Day-$D$ demand values are completely excluded.
- **Frozen Model Configuration (Selected strictly on `2024` CV, zero re-tuning):**
  - **Model ID:** `tuned_gbr_trial24` (`sklearn.ensemble.GradientBoostingRegressor`)
  - **Target Formulation:** Causal ratio $\hat{r}_t = \hat{y}_t / L_{D-1}$, reconstructed to MW via $\hat{y}_t = \hat{r}_t \times \text{load\_issue\_roll24\_mean\_mw}_{D-1}$.
  - **Frozen Hyperparameters:** `n_estimators=300`, `learning_rate=0.05`, `max_depth=5`, `min_samples_leaf=15`, `subsample=0.7`, `max_features=0.5`, `loss="squared_error"`, `random_state=42`.
  - **Training Pool & Runtime:** Fitted solely on `2023-01-31`–`2024-12-31` observed rows (`17.246s` fit time; `0.111s` inference over all `8,760` hours of `2025`).

---

## 3. Baseline Comparison & Final `2025` Holdout Leaderboard (`n = 8,745` Observed Hours)

| Rank | Model (All Trained `<= 2024-12-31`) | MAE (MW) | RMSE (MW) | MAPE (%) | WAPE (%) | sMAPE (%) | MBE (MW) | $R^2$ | Gain vs. Best Naive |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`tuned_gbr_trial24` (Phase 07 Selected)** | **`11.874`** | `15.346` | **`2.764`** | **`2.763`** | **`2.781`** | `-3.018` | `0.9726` | **`+22.96%`** |
| 2 | `ridge_raw_mw` (Full `2023-24` refit reference) | `11.891` | **`15.108`** | `2.839` | `2.767` | `2.816` | `+2.643` | **`0.9734`** | `+22.85%` |
| 3 | `gbr_exact_global_ratio` (Untuned Phase 06) | `12.001` | `15.472` | `2.809` | `2.793` | `2.821` | `-2.284` | `0.9722` | `+22.13%` |
| 4 | `hgbr_global_ratio_l1` (Untuned Phase 06) | `12.005` | `15.565` | `2.807` | `2.794` | `2.817` | `-1.878` | `0.9718` | `+22.11%` |
| 5 | `hgbr_global_ratio_l2` (Phase 06 top CV) | `12.071` | `15.675` | `2.810` | `2.809` | `2.828` | `-3.049` | `0.9714` | `+21.68%` |
| 6 | `ridge_ratio` (Full `2023-24` refit reference) | `12.108` | `15.369` | `2.887` | `2.818` | `2.862` | `+3.126` | `0.9725` | `+21.44%` |
| 7 | `rf_global_ratio_ref` | `12.139` | `15.676` | `2.845` | `2.825` | `2.845` | `-0.644` | `0.9714` | `+21.24%` |
| 8 | `hgbr_direct_multioutput_24d_ratio` | `12.301` | `15.997` | `2.850` | `2.863` | `2.870` | `-3.449` | `0.9702` | `+20.19%` |
| 9 | `hgbr_global_raw_mw` (No ratio normalization) | `12.431` | `16.279` | `2.868` | `2.893` | `2.894` | `-3.993` | `0.9692` | `+19.34%` |
| 10 | `hgbr_per_horizon_24_ratio` | `12.567` | `16.467` | `2.894` | `2.924` | `2.923` | `-4.768` | `0.9685` | `+18.46%` |
| 11 | `seasonal_naive_daytype` (Strongest Baseline) | `15.412` | `20.416` | `3.675` | `3.587` | `3.675` | `-0.368` | `0.9515` | `0.00%` |
| 12 | `prev_day_same_hour` | `17.576` | `22.725` | `4.131` | `4.090` | `4.133` | `-0.093` | `0.9399` | `-14.04%` |
| 13 | `prev_week_same_hour` | `19.144` | `24.650` | `4.571` | `4.455` | `4.565` | `-0.676` | `0.9293` | `-24.21%` |
| 14 | `seasonal_naive_4wk_avg` | `24.851` | `30.993` | `6.016` | `5.783` | `6.003` | `-1.330` | `0.8882` | `-61.24%` |
| 15 | `naive_persistence` (`D-1 23:00` flat) | `73.010` | `88.548` | `17.570` | `16.989` | `18.241` | `-20.429` | `0.0878` | `-373.72%` |

### Generalization & Surprising Linear Benchmark Observation (`2024 CV -> 2025 Test`)
- **`tuned_gbr_trial24` generalizes cleanly:** `2024 CV` `11.554 MW` -> `2025 Test` `11.874 MW` (`+0.320 MW`, reflecting `+4.90%` higher average load MW), while **percentage `WAPE` (`2.820% -> 2.763%`), `MAPE` (`2.820% -> 2.764%`), and $R^2$ (`0.9704 -> 0.9726`) all improved** on `2025`, and tuning advantage over untuned `hgbr_global_ratio_l2` widened from `0.054 MW` (`2024 CV`) to **`0.197 MW`** (`2025` test).
- **Ratio Normalization Advantage Over Raw-MW GBDT:** `hgbr_global_raw_mw` degraded `+0.576 MW` CV->Test (`11.855 -> 12.431 MW`), and failed by `-49.74 MW` bias when `2025` surpassed `2024`'s `631.6 MW` ceiling.
- **Candid Note on `ridge_raw_mw`:** Once refitted with full `2023–2024` coverage (`0` missing winter months, unlike CV Fold 1), Ridge regression (`11.891 MW` MAE, **`15.108 MW` RMSE**, `+2.643 MW` MBE) nearly matched `tuned_gbr_trial24` in MAE and slightly edged it in RMSE due to unconstrained linear trend extrapolation (`+4.9%` growth) vs tree-leaf shrinkage (`-3.018 MW` MBE). A linear+GBDT hybrid ensemble is a clear candidate for future production work.

![2025 Holdout Leaderboard and CV Generalization](figures/final_evaluation/01_test_leaderboard_and_generalization.png)

---

## 4. Horizon Accuracy, Forecast Bias, Peak Accuracy & Stability (`2025`)

### 4.1 All 24 Forecast Horizons (`D-1 23:00` -> `D 00:00..23:00`)
- **Best Overnight Horizons (`h = 1..5` / `00:00–04:00`):** `MAE = 7.45–8.27 MW`, `RMSE = 9.59–10.36 MW`, `WAPE = 2.28–2.31%`, near-zero bias (`-1.10` to `+2.11 MW`), gaining **`+42.2% to +44.4%`** over `seasonal_naive_daytype`.
- **Daytime & Morning Ramp (`h = 6..18` / `05:00–17:00`):** `MAE = 9.30–13.65 MW`, `WAPE = 2.36–3.15%`, mild negative bias (`-1.33` to `-4.83 MW`).
- **Evening Peak Window (`h = 19..22` / `18:00–21:00`):** Error peaks alongside demand surges: `h=19` (`16.17 MW`), **`h=20 / 19:00` worst overall (`MAE = 17.372 MW`, `RMSE = 22.148 MW`, `MBE = -8.282 MW`, `Max AbsErr = 80.635 MW`)**, `h=21` (`16.00 MW`), `h=22` (`14.89 MW`).

### 4.2 Peak-Demand Prediction Accuracy (`2025`)
- **By Load Quantiles (`reports/experiments/phase09_test_peak_regimes.csv`):**
  - `Low (<= P10)`: `MAE = 6.910 MW`, `MBE = +1.120 MW` (`WAPE = 2.786%`)
  - `Mid-Range (P10–P90)`: `MAE = 11.759 MW`, `MBE = -2.400 MW` (`WAPE = 2.709%`)
  - `High Peak (P90–P95)`: `MAE = 16.383 MW`, `MBE = -9.471 MW`
  - `Extreme Peak (>= P95)`: **`MAE = 19.110 MW`, `MBE = -14.696 MW`** (`3.194%` WAPE) vs `23.751 MW` for `Raw-MW HistGBR`.
- **Daily Peak Amplitude & Timing (`365` days):**
  - Exact daily peak-hour match: **`84.11%`** (`307 / 365` days); within `±1` hour: **`99.73%`** (`364 / 365` days).
  - Daily maximum MW error: `MAE = 17.543 MW`, `MBE = -9.129 MW`.
- **Extrapolation Beyond Training Ceiling (`> 631.6 MW`, `n = 36` hours up to `675.0 MW`):**
  - **`tuned_gbr_trial24`:** `MAE = 26.077 MW`, `MBE = -23.985 MW`
  - **`hgbr_global_raw_mw` (ceiling failure):** **`MAE = 49.738 MW`, `MBE = -49.738 MW`** (`naive = 24.283 MW`).

### 4.3 Stability Across Days, Months, Seasons & Holidays
- **365-Day MAE Distribution:** Mean `11.872 MW` (std `5.109 MW`), **median `10.599 MW`** (IQR `6.176 MW`), `P90 = 18.804 MW`, `P95 = 21.447 MW`, min `4.459 MW` (`2025-04-12`), max `37.452 MW` (`2025-07-11`). Overall **`76.71%` (`280 / 365`)** days have `MAE <= 15 MW` and **`92.05%` (`336 / 365`)** have `<= 20 MW`.
- **Monthly & Seasonal Stability (`reports/experiments/phase09_test_seasonal_metrics.csv`):**
  - By MAE: `Summer` `11.444 MW` (`MBE -3.933 MW`), `Winter` `11.671 MW` (`2.341%` WAPE, `MBE -1.649 MW`), `Post-monsoon` `11.933 MW` (`2.556%` WAPE), `Monsoon` `12.319 MW` (**highest `3.227%` WAPE**; June `13.34 MW`, July `12.95 MW`, max error `80.635 MW` on `2025-08-16`).
- **Holidays & Transitions (`reports/experiments/phase09_test_holiday_metrics.csv`):** `Holiday` (`n=168h`) scored **`10.676 MW` MAE** (`2.679%` WAPE, `+75.18%` over naive `43.01 MW`), whereas **`Day-After-Holiday`** replicated Phase 08's worst transition pattern (**`16.315 MW` MAE, `MBE = -13.511 MW`, `3.684%` WAPE**, worst `2025-08-16` post-Independence Day `80.635 MW`).

![2025 Forecast Windows, Peak Exceedance and Horizons](figures/final_evaluation/02_test_forecasts_and_peaks_2025.png)
![2025 Daily Stability, Monthly Bias and Decile Errors](figures/final_evaluation/03_test_stability_and_bias.png)

---

## 5. Model Explainability (`SHAP` Unavailable -> Native Permutation, Group Ablation, Period Shifts & 2D PDP)

**Note on SHAP Compatibility:** `shap` is not installed in the isolated project `.venv` (nor added unnecessarily). Explainability is rigorously quantified via native `.feature_importances_`, out-of-sample MW-scale **permutation importance** (`n_repeats=5` across `8,745` test hours), **correlated group permutation**, **seasonal importance tracking**, and **2D partial dependence**.

### 5.1 Which Features Contribute Most vs. Least? (`phase09_permutation_importance_periods.csv`)
- **Top 5 Contributors (Individual Permutation MAE Increase & Tree Impurity):**
  1. `rel_load_prev_day_same_hour`: **`+20.900 MW`** (impurity `0.41183`)
  2. `rel_load_latest_same_daytype`: **`+16.952 MW`** (impurity `0.30625`)
  3. `rel_load_lag_48h`: **`+6.612 MW`** (impurity `0.11577`)
  4. `rel_load_prev_week_same_hour`: **`+3.317 MW`** (impurity `0.09066`)
  5. `rel_load_at_issue`: **`+1.324 MW`** (impurity `0.00334`)
  *(Followed by `day_of_week` `+0.954 MW`, `load_lag_72h_mw` `+0.851 MW`, `is_holiday` `+0.625 MW`, `hour` `+0.339 MW`, `load_latest_same_daytype_mw` `+0.252 MW`, and top weather indicator `temp_issue_roll24_max_c` `+0.236 MW`.)*
- **Least Contributing Features:** `13` of `63` features produced `<= 0.000 MW` MAE change when permuted individually (`load_hist_expanding_peak_mw`, `is_season_winter/monsoon`, `hdd_prev_day_same_hour`, `load_issue_roll30d_peak_mw`, `cdh_prev_day_same_hour`, `load_issue_roll24_max_mw`, `load_issue_1h_change_mw`, `load_lag_48h_mw`, `load_issue_roll168_std_mw`, `load_issue_roll24_std_mw`, `load_prev_week_same_hour_mw`, `doy_cos`), because redundant absolute-MW stats and binary season flags are subsumed by continuous relative shape ratios.

### 5.2 Does the Model Rely Excessively on Recent Historical Demand?
- **Yes — heavily quantified by Joint Group Permutation (`phase09_group_permutation_importance_2025.csv`):**
  - Permuting all **`5` Historical Load Ratio features** simultaneously collapses `2025` holdout MAE by **`+67.636 MW`** (`±0.629 MW`).
  - By comparison: `Calendar, Weekday & Holidays (14 cols)` = **`+2.557 MW`**, `Raw Historical & Rolling Load MW (20 cols)` = **`+1.704 MW`**, `Pre-Issue Weather & Degree-Hours (15 cols)` = **`+0.660 MW`**, `Cyclical (8 cols)` = `+0.399 MW`, `Forecast Horizon (1 col)` = `+0.186 MW`.
  - Plus, `load_issue_roll24_mean_mw` operates outside the trees as the multiplicative baseline MW anchor. **Conclusion:** `Trial #24` is overwhelmingly an autoregressive diurnal-ratio forecaster modulated lightly by calendar/holiday/weather adjustments.

### 5.3 Does Feature Importance Change Across Periods?
- **Yes — both magnitude and relative ranking shift across seasons:**
  - Spearman rank consistency across `63` features sits at **`ρ = 0.6398`** (`2024 CV vs 2025`), `0.6632` (`Winter 25`), `0.7174` (`Summer 25`), `0.7066` (`Monsoon 25`), and `0.6633` (`Post-monsoon 25`).
  - **Summer & Monsoon:** `rel_load_prev_day_same_hour` surges to **`+25.95 MW`** / **`+27.31 MW`** (`Historical Load Ratios` group = `+77.35` / `+80.35 MW`) while pre-issue weather rises to **`+0.860 MW`** (Summer cooling).
  - **Winter & Post-monsoon:** `rel_load_latest_same_daytype` **`(+8.28 / +12.63 MW)` overtakes `rel_load_prev_day_same_hour` `(+7.45 / +12.07 MW)`**, `rel_load_at_issue` gains importance (`+0.89 / +1.03 MW` vs `+0.25 MW` Summer), and Pre-Issue Weather contributes near zero (`-0.028 MW` Winter, `+0.264 MW` Post-monsoon).

### 5.4 Key Feature Interactions (2D Partial Dependence)
- **`rel_load_prev_day_same_hour × rel_load_latest_same_daytype`:** Strong monotonic joint interaction spanning predicted ratios **`0.7811` to `1.2150`** (`+0.434` range) — confirming non-linear blending between yesterday's shape and same-daytype history.
- **`hour × temp_at_issue_c`:** Span across the grid is only **`0.9877` to `0.9963`** (`0.0086` range), demonstrating that static `D-1` temperature adds only subtle evening modulation once historical load profiles are conditioned on.

![Explainability: Individual and Group Permutation Importance](figures/final_evaluation/04_explainability_feature_importance.png)
![Explainability: Period Shifts and 2D Partial Dependence](figures/final_evaluation/05_explainability_periods_and_interactions.png)

---

## 6. Model Limitations, Failure Conditions & Operational Readiness Statement

Despite strong test metrics (`MAE = 11.874 MW`, `WAPE = 2.763%`, `R² = 0.9726`), **this model is NOT declared production-ready on the basis of its test score alone**. Consistent with Phase 08 & Phase 09 findings, deployment requires addressing six operational gaps:
1. **Unpredicted Weather Shocks:** No NWP day-ahead weather forecast (`T_D`, humidity, rain, cloud cover) is fed to the model; abrupt cooling/warming shifts cause `58%` of `>= 40 MW` misses (`up to 80.6 MW`).
2. **Post-Holiday Rebound Bias:** Anchoring on `D-1` holiday `roll24` averages under-forecasts `Day-After-Holiday` recovery (`MBE = -13.51 MW`, `MAE = 16.32 MW` in `2025`).
3. **Peak Compression & Growth Lag:** Annual ~`5%` demand growth (`675.0 MW` `2025` max) induces `-3.02 MW` overall MBE and `-14.70 MW` bias on extreme peaks (`>= P95`), while unregularized linear Ridge (`11.89 MW` MAE, `+2.64 MW` MBE) proves annual drift modeling must be incorporated (e.g., GBDT+Ridge trend blend or periodic retraining).
4. **Operational Gate Cutoff:** Results above evaluate `issue_hour=23:00`; morning day-ahead market clearing (`issue_hour=12:00`, adding `11h` forecasting lag) degrades operational accuracy unless intra-day `D-1` estimation is engineered.
5. **Missing Telemetry Propagation:** Multi-hour SCADA `NaN` gaps on `D-1` degrade `D` accuracy via imputed lags.
6. **Point-Forecast Only:** Production dispatch reserves require calibrated `P10 / P50 / P90` quantile intervals alongside deterministic point estimates.

---

## 7. Saved Phase 09 Deliverables
- Module & Runner: `src/evaluation/final_evaluation.py`, `scripts/run_phase09_final_evaluation.py`
- Visualizations: `reports/figures/final_evaluation/01_...png` through `05_...png`
- Test Predictions & Tables: `data/processed/phase09_final_test_predictions_2025.parquet`, `reports/experiments/phase09_*.csv` (`14` tables), `reports/experiments/phase09_summary.json`
- Automated Verification: `tests/test_final_evaluation.py` (`1/1 OK`)
