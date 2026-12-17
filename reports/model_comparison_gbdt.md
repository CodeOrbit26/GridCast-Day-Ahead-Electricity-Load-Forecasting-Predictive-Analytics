# Gradient Boosting Model Comparison Report — Phase 06

**Evaluation Protocol:** `DayAheadExpandingCV` across `6` seasonal 2024 folds (`8,774` observed validation hours; `2025` holdout test set kept **100% untouched**)
**Features Used:** All `63` leakage-safe Phase 04 features (`issue_hour = D-1 23:00`, zero future demand or realized future weather)
**Reproducibility Seed:** `RANDOM_STATE = 42`

---

## 1. Algorithm Selection & Compatibility Justification

| Algorithm | Status | Technical Justification |
|---|---|---|
| **`HistGradientBoostingRegressor`** (`scikit-learn==1.9.1`) | **SELECTED** | Native histogram-binned GBDT (LightGBM-inspired) already included in `requirements.txt` and `.venv`. Trains `~15×` faster than exact splits, supports L2, L1, and quantile objectives natively, and preserves zero-bloat offline reproducibility. |
| **`GradientBoostingRegressor`** (`scikit-learn==1.9.1`) | **SELECTED** | Classic exact-split stochastic GBDT included in `.venv` for direct algorithmic comparison against histogram binning. |
| `XGBoost` | **DEFERRED** | Absent from `requirements.txt`/`.venv`; avoided unnecessary external binary installations while histogram + exact GBDTs cover the algorithmic paradigm cleanly. |
| `LightGBM` | **DEFERRED** | Absent from `requirements.txt`/`.venv`; `HistGradientBoostingRegressor` directly implements LightGBM-style histogram binning. |
| `CatBoost` | **DEFERRED** | Absent from `requirements.txt`/`.venv`; all features are numeric, cyclical, or one-hot encoded without high-cardinality categorical columns. |

*Reference Benchmarks:* `RandomForestRegressor` (bagging tree benchmark) alongside Phase 05 CV benchmarks (`seasonal_naive_daytype`, `prev_day_same_hour`, `prev_week_same_hour`, `ridge_raw_mw`, `ridge_ratio`).

---

## 2. Unified 2024 Expanding-Window CV Leaderboard (`8,774` Observed Hours)

| Rank | Model ID | Strategy | Target | CV Fit Time (s) | Full `23–24` Fit (s) | MAE (MW) | RMSE (MW) | MAPE (%) | WAPE (%) | sMAPE (%) | MBE (MW) | $R^2$ | Gain vs. Best Baseline |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`hgbr_global_ratio_l2`** | Global Pooled | Ratio | **`9.07`** | **`1.74`** | **`11.608`** | **`15.167`** | **`2.831`** | **`2.833`** | **`2.841`** | `-2.309` | **`0.9701`** | **`+25.24%`** (`-3.919 MW`) |
| **2** | `gbr_exact_global_ratio` | Global Pooled | Ratio | `142.48` | `35.01` | `11.774` | `15.346` | `2.884` | `2.874` | `2.892` | `-1.892` | `0.9693` | `+24.17%` (`-3.753 MW`) |
| **3** | `hgbr_global_ratio_l1` | Global Pooled | Ratio | `12.83` | `2.24` | `11.854` | `15.396` | `2.903` | `2.894` | `2.911` | `-2.121` | `0.9691` | `+23.66%` (`-3.673 MW`) |
| **4** | `hgbr_global_raw_mw` | Global Pooled | Raw MW | `8.98` | `1.81` | `11.855` | `15.450` | `2.885` | `2.894` | `2.904` | `-3.359` | `0.9689` | `+23.65%` (`-3.672 MW`) |
| **5** | `rf_global_ratio_ref` | Global Pooled | Ratio | `15.23` | `3.93` | `12.054` | `15.766` | `2.974` | `2.942` | `2.972` | **`-0.800`** | `0.9676` | `+22.37%` (`-3.473 MW`) |
| **6** | `hgbr_direct_multioutput_24d_ratio` | Direct 24-Output Daily | Ratio | `105.40` | `21.29` | `12.472` | `16.410` | `3.055` | `3.044` | `3.070` | `-2.715` | `0.9649` | `+19.68%` (`-3.055 MW`) |
| **7** | `hgbr_per_horizon_24_ratio` | 24 Horizon Models | Ratio | `79.76` | `15.90` | `12.553` | `16.567` | `3.070` | `3.064` | `3.086` | `-3.374` | `0.9643` | `+19.15%` (`-2.974 MW`) |
| **8** | `ridge_raw_mw` *(Phase 05)* | Global Pooled | Raw MW | — | — | `14.840` | `19.979` | `3.535` | `3.622` | `3.600` | `-7.163` | `0.9480` | `+4.42%` (`-0.687 MW`) |
| **9** | `ridge_ratio` *(Phase 05)* | Global Pooled | Ratio | — | — | `15.404` | `21.119` | `3.653` | `3.760` | `3.728` | `-7.545` | `0.9419` | `+0.79%` (`-0.123 MW`) |
| **10** | `seasonal_naive_daytype` *(Best Baseline)* | Day-Type Lookup | Raw MW | `0.00` | — | `15.527` | `20.740` | `3.884` | `3.790` | `3.877` | `-0.193` | `0.9440` | `0.00%` (Ref) |
| **11** | `prev_day_same_hour` | Lag 24h | Raw MW | `0.00` | — | `16.672` | `21.671` | `4.116` | `4.069` | `4.116` | `-0.119` | `0.9389` | `-7.37%` |
| **12** | `prev_week_same_hour` | Lag 168h | Raw MW | `0.00` | — | `19.057` | `24.485` | `4.792` | `4.652` | `4.792` | `-0.410` | `0.9220` | `-22.73%` |

![GBDT CV Comparison](figures/18_gbdt_cv_comparison.png)

---

## 3. Strategy & Architecture Findings

### 3.1 Does Gradient Boosting Outperform Baselines & Linear Regression?
**Yes — decisively across every fold and every hour of the day.**
- **`hgbr_global_ratio_l2`** cuts pooled 2024 CV MAE by **`25.24%`** (`11.608 MW` vs. `15.527 MW` for `seasonal_naive_daytype`), reduces RMSE by **`26.87%`** (`15.167` vs. `20.740 MW`), improves $R^2$ from `0.9440` to **`0.9701`**, and also beats Random Forest (`12.054 MW`) and linear `Ridge` (`14.840 MW`).
- Crucially, unlike linear `Ridge` (which collapsed to `32.331 MW` MAE in Fold 1 due to unseen January calendar wrap-around), `hgbr_global_ratio_l2` maintains tight, stable accuracy across all 6 seasonal folds (`10.692–12.936 MW` MAE).

### 3.2 Multi-Horizon Strategy Comparison: Global Pooled vs. 24-Output vs. 24 Separate Models
1. **Global Pooled (`11.608 MW`, `9.07s`):** Clearly outperforms both `Direct 24-Output Daily` (`12.472 MW`, `105.40s`) and `24 Separate Horizon Models` (`12.553 MW`, `79.76s`) while training `9–12×` faster.
   - *Why:* Each CV fold spans `335–640` calendar days (`8,040–15,360` hourly rows). Per-horizon and daily-vector models partition training down to only `335–640` rows per target (with fewer than `10` holiday days in early folds), causing higher variance during daytime and holiday transitions (`08:00–21:00`). Pooling across hours shares sample strength on holiday, weather, and seasonal interactions.
2. **Direct 24-Output (`12.472 MW`) vs. 24 Per-Horizon (`12.553 MW`):** Direct daily multi-output narrowly outperforms independent per-horizon models because each of the 24 regressors sees yesterday's entire 24-hour shape vector simultaneously rather than only one hour's lag.
3. **Histogram GBDT vs. Exact GBDT:** `HistGradientBoostingRegressor` (`11.608 MW` in `9.07s`) matches and slightly edges exact-split `GradientBoostingRegressor` (`11.774 MW` in `142.48s`) at **`15.7×` lower training time**.
4. **Ratio Target vs. Raw MW Target:** Even within 2024 CV, normalizing target by causal recent level (`y / load_issue_roll24_mean_mw`) improves MAE (`11.608` vs `11.855 MW`) and reduces negative under-forecast bias (`-2.309` vs `-3.359 MW`).

---

## 4. Visual Verification (2024 CV Out-of-Fold Diagnostics)

![Actual vs Predicted CV](figures/19_gbdt_actual_vs_predicted_cv.png)
![CV Fold and Horizon Errors](figures/20_gbdt_cv_fold_and_horizon_errors.png)

**Observations:**
- In **Fold 1 (Jan 2024)**, `hgbr_global_ratio_l2` tracks winter peaks smoothly where linear `Ridge` biased low by `-42 MW`.
- In **Fold 4 (Independence Day, `15 Aug 2024`)**, `hgbr_global_ratio_l2` captures both the holiday reduction and the next-day recovery.
- In **Fold 6 (Christmas, `25 Dec 2024`)**, `hgbr_global_ratio_l2` avoids `seasonal_naive_daytype`'s severe overnight drop (caused by copying October's Diwali holiday into December).
- Across target hours, `hgbr_global_ratio_l2` achieves `~7.6–8.4 MW` MAE overnight (`00:00–04:00`) and `~16.0–16.5 MW` during evening peaks (`18:00–21:00`), consistently beating baselines across every hour.

---

## 5. Saved Model Artifacts & Tracking Files
- Trained Models (`2023–2024` pool only): `models/phase06_*.joblib` (`7` artifacts)
- Experiment Tracking: `reports/experiments/phase06_experiments.csv`, `phase06_cv_comparison.csv`, `phase06_cv_fold_metrics.csv`, `phase06_cv_hourly_metrics.csv`, `phase06_summary.json`
- CV Predictions: `data/processed/phase06_cv_predictions_2024.parquet`
- Figures: `reports/figures/18_gbdt_cv_comparison.png`, `19_gbdt_actual_vs_predicted_cv.png`, `20_gbdt_cv_fold_and_horizon_errors.png`
