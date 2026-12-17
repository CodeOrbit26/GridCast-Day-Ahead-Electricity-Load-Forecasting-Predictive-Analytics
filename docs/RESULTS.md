# Verified Quantitative Results — Chronological `2025` Holdout

All final performance metrics were measured **once** on the untouched chronological test set (`2025-01-01 00:00:00+05:30` to `2025-12-31 23:00:00+05:30`; `8,745` genuinely observed hours across `365` days; `15` causally imputed hours excluded) using frozen models trained solely on `<= 2024-12-31`.

---

## 1. Final `2025` Model Leaderboard (`reports/experiments/phase09_test_leaderboard_2025.csv`)

| Rank | Model | MAE (MW) | RMSE (MW) | MAPE (%) | WAPE (%) | sMAPE (%) | MBE (MW) | $R^2$ | Gain vs. Naive Daytype |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`tuned_gbr_trial24` (Approved Frozen)** | **`11.874`** | `15.346` | **`2.764`** | **`2.763`** | **`2.781`** | `-3.018` | `0.9726` | **`+22.96%`** |
| 2 | `ridge_raw_mw` (Refitted on full `2023–24`) | `11.891` | **`15.108`** | `2.839` | `2.767` | `2.816` | `+2.643` | **`0.9734`** | `+22.85%` |
| 3 | `gbr_exact_global_ratio` | `12.001` | `15.472` | `2.809` | `2.793` | `2.821` | `-2.284` | `0.9722` | `+22.13%` |
| 5 | `hgbr_global_ratio_l2` | `12.071` | `15.675` | `2.810` | `2.809` | `2.828` | `-3.049` | `0.9714` | `+21.68%` |
| 6 | `ridge_ratio` | `12.108` | `15.369` | `2.887` | `2.818` | `2.862` | `+3.126` | `0.9725` | `+21.44%` |
| 8 | `hgbr_direct_multioutput_24d_ratio` | `12.301` | `15.997` | `2.850` | `2.863` | `2.870` | `-3.449` | `0.9702` | `+20.19%` |
| 9 | `hgbr_global_raw_mw` | `12.431` | `16.279` | `2.868` | `2.893` | `2.894` | `-3.993` | `0.9692` | `+19.34%` |
| 10 | `hgbr_per_horizon_24_ratio` | `12.567` | `16.467` | `2.894` | `2.924` | `2.923` | `-4.768` | `0.9685` | `+18.46%` |
| 11 | `seasonal_naive_daytype` (Best Baseline) | `15.412` | `20.416` | `3.675` | `3.587` | `3.675` | `-0.368` | `0.9515` | `0.00%` |
| 12 | `prev_day_same_hour` | `17.576` | `22.725` | `4.131` | `4.090` | `4.133` | `-0.093` | `0.9399` | `-14.04%` |
| 13 | `prev_week_same_hour` | `19.144` | `24.650` | `4.571` | `4.455` | `4.565` | `-0.676` | `0.9293` | `-24.21%` |
| 14 | `seasonal_naive_4wk_avg` | `24.851` | `30.993` | `6.016` | `5.783` | `6.003` | `-1.330` | `0.8882` | `-61.24%` |
| 15 | `naive_persistence` | `73.010` | `88.548` | `17.570` | `16.989` | `18.241` | `-20.429` | `0.0878` | `-373.72%` |

---

## 2. Generalization, Stability, Peak Accuracy & Horizons (`tuned_gbr_trial24`)
- **CV-to-Holdout Generalization:** `2024 CV MAE = 11.554 MW` -> `2025 Test MAE = 11.874 MW` (`+0.320 MW` across `+4.90%` higher average load), while **`WAPE` (`2.820% -> 2.763%`), `MAPE` (`2.820% -> 2.764%`), and $R^2$ (`0.9704 -> 0.9726`) all improved**.
- **Forecast Horizons (`h = 1..24`):**
  - Overnight troughs (`h = 1..5`, `00:00–04:00`): `7.45–8.27 MW` MAE, `2.28–2.31%` WAPE, near-zero bias (`-1.10` to `+2.11 MW`).
  - Evening peak (`h = 19..22`, `18:00–21:00`): `14.89–17.37 MW` MAE; **`h = 20` (`19:00`) is worst** (`MAE = 17.372 MW`, `RMSE = 22.148 MW`, `MBE = -8.282 MW`, `Max AbsErr = 80.635 MW`).
- **Peak Demand Accuracy:**
  - `Low (<= P10)`: `MAE = 6.910 MW` (`MBE = +1.120 MW`); `Mid-Range (P10–P90)`: `MAE = 11.759 MW`; `High Peak (P90–P95)`: `MAE = 16.383 MW` (`MBE = -9.471 MW`); `Extreme Peak (>= P95)`: **`MAE = 19.110 MW` (`MBE = -14.696 MW`)**.
  - On the **`36` unseen `2025` hours exceeding `2023–2024` max (`631.6 MW`, up to `675.0 MW`)**: `tuned_gbr_trial24` achieves `26.077 MW` MAE (`MBE = -23.985 MW`), cutting error nearly in half vs raw-MW GBDT (`hgbr_global_raw_mw` `49.738 MW` MAE, `MBE = -49.738 MW`).
  - **Daily Peak Timing (`365` days):** Exact peak-hour match **`84.11%`**; within `±1h` **`99.73%`** (`364 / 365` days); daily peak magnitude MAE = `17.543 MW` (`MBE = -9.129 MW`).
- **365-Day Daily Stability:** Median daily MAE **`10.599 MW`** (`IQR = 6.176 MW`, `P90 = 18.804 MW`, `P95 = 21.447 MW`, range `4.459–37.452 MW`); **`76.71%`** (`280 / 365`) days `<= 15 MW` MAE and **`92.05%`** (`336 / 365`) `<= 20 MW`.

---

## 3. Explainability Highlights (`2025` Holdout)
*(Note: `shap` is not installed in the minimal environment; all importances are measured via native tree impurity, out-of-sample MW permutation `n_repeats=5`, seasonal rank correlation, and 2D partial dependence.)*
- **Top Features (MW Permutation Increase):** `rel_load_prev_day_same_hour` (`+20.900 MW`), `rel_load_latest_same_daytype` (`+16.952 MW`), `rel_load_lag_48h` (`+6.612 MW`), `rel_load_prev_week_same_hour` (`+3.317 MW`), `rel_load_at_issue` (`+1.324 MW`).
- **Correlated Group Reliance:** Permuting all **`5` Historical Load Ratios** jointly collapses MAE by **`+67.636 MW`** vs `+2.557 MW` (`14` Calendar/Holiday cols), `+1.704 MW` (`20` Raw MW lags), and `+0.660 MW` (`15` Pre-Issue Weather cols).
- **Period Shift (`Spearman rho = 0.6398–0.7174`):** `rel_load_prev_day_same_hour` leads in Summer/Monsoon (`+25.95 / +27.31 MW`), while `rel_load_latest_same_daytype` overtakes in Winter/Post-monsoon (`+8.28 / +12.63 MW` vs `+7.45 / +12.07 MW`).
