# Baseline Forecasting Report — Phase 03

**Dataset:** `data/processed/regional_demand_hourly_clean.parquet`
**Evaluation Window (Holdout):** `2025-01-01 00:00:00+05:30` to `2025-12-31 23:00:00+05:30`
**Forecast Volume:** `8,760` issued hourly forecasts (`365` days × `24` hours); metrics evaluated strictly on **`8,745` genuinely observed hours** (`15` causally imputed target hours excluded via `is_observed`).
**Leakage Guarantee:** All models predict all 24 hours of day $D$ solely from `df.loc[:issue_ts]` truncated strictly at the forecast origin on day $D-1$ (verified by perturbation invariance tests). Zero gradient boosting or ML models were trained in Phase 03.

---

## 1. Baseline Benchmark Comparison (`2025` Holdout)

### 1.1 Primary Operational Cutoff (`issue_hour = D-1 23:00`)

| Rank | Model | MAE (MW) | RMSE (MW) | MAPE (%) | WAPE (%) | sMAPE (%) | MBE (MW) | $R^2$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Seasonal-Naive (Latest Matching Day-Type)** | **`15.412`** | **`20.416`** | **`3.675`** | **`3.587`** | **`3.675`** | `-0.368` | **`0.9515`** |
| **2** | Previous-Day Same-Hour (`lag 24h`) | `17.576` | `22.725` | `4.131` | `4.090` | `4.133` | **`-0.093`** | `0.9399` |
| **3** | Previous-Week Same-Hour (`lag 168h`) | `19.144` | `24.650` | `4.571` | `4.455` | `4.565` | `-0.676` | `0.9293` |
| **4** | Seasonal-Naive (4-Week Similar-Day Avg) | `24.851` | `30.993` | `6.016` | `5.783` | `6.003` | `-1.330` | `0.8882` |
| **5** | Naive (Issue-Time Persistence) | `73.010` | `88.548` | `17.570` | `16.989` | `18.241` | `-20.429` | `0.0878` |

*Sign convention:* `MBE = mean(pred - actual)` (negative indicates under-forecasting). `sMAPE` uses `200 * |pred - actual| / (|actual| + |pred|)`.

### 1.2 Earlier Market Cutoff Simulation (`issue_hour = D-1 12:00`)

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | WAPE (%) | MBE (MW) | $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **Seasonal-Naive (Latest Matching Day-Type)** | **`15.987`** | **`21.087`** | **`3.818`** | **`3.720`** | `-0.413` | `0.9483` |
| Previous-Day Same-Hour (`D-1` up to `12h`, `D-2` for `13–23h`) | `18.653` | `24.081` | `4.363` | `4.341` | `-0.148` | `0.9325` |
| Previous-Week Same-Hour (`lag 168h`) | `19.144` | `24.650` | `4.571` | `4.455` | `-0.676` | `0.9293` |
| Seasonal-Naive (4-Week Similar-Day Avg) | `24.851` | `30.993` | `6.016` | `5.783` | `-1.330` | `0.8882` |
| Naive (Issue-Time Persistence at `12:00`) | `58.592` | `79.103` | `16.398` | `13.634` | `+13.583` | `0.2720` |

![Baseline Comparison](figures/13_baseline_comparison.png)

---

## 2. Which Baseline Is Strongest and Why?

**`seasonal_naive_daytype` (Seasonal-Naive — Latest Matching Day-Type)** is clearly the strongest baseline under both operational cutoffs (`MAE = 15.412 MW`, `WAPE = 3.587%`, `R² = 0.9515` at `D-1 23:00`; `MAE = 15.987 MW` at `D-1 12:00`), outperforming `prev_day_same_hour` by **`12.3%` in MAE (`-2.164 MW`)** and `prev_week_same_hour` by **`19.5%` in MAE (`-3.732 MW`)**.

### Day-Type MAPE (%) Breakdown (Primary Issue Cutoff `D-1 23:00`)

| Day Type | Naive Persistence | Prev-Day Same-Hour | Prev-Week Same-Hour | Seasonal-Naive (Day-Type) | Seasonal-Naive (4-Wk Avg) |
|---|---:|---:|---:|---:|---:|
| **Weekday (Mon–Fri)** | `17.55%` | `3.90%` | `4.56%` | **`3.23%`** | `5.95%` |
| **Saturday** | `17.66%` | **`3.81%`** | `4.05%` | `4.05%` | `5.72%` |
| **Sunday** | `17.78%` | `5.04%` | **`4.42%`** | `4.44%` | `6.03%` |
| **Holiday** | `16.13%` | **`8.06%`** | `9.99%` | `11.44%` | `10.68%` |

**Why each model performs as observed:**
1. **Why `seasonal_naive_daytype` wins overall:** Because Monday–Friday share nearly identical load profiles (`Weekday` accounts for `~70%` of the year), grabbing the *most recent matching non-holiday weekday* achieves **`3.23%` MAPE** on weekdays—eliminating the Sunday-to-Monday regime mismatch that hurts `prev_day_same_hour` (`3.90%`) and avoiding the 7-day weather/seasonal staleness of `prev_week_same_hour` (`4.56%`). It also skips holidays when forecasting the day *after* a holiday (such as `Sat 16 Aug 2025`, where `prev_day_same_hour` copied Independence Day `15 Aug` and under-predicted by ~100 MW).
2. **Where `seasonal_naive_daytype` still fails:** On `Holiday` days (`11.44%` MAPE), the most recent prior holiday often occurred weeks or months earlier in a completely different season (for instance, predicting Christmas `25 Dec 2025` from Diwali `20 Oct 2025` under-forecasts winter overnight demand).
3. **Why `prev_day_same_hour` ranks second (`17.576 MW` MAE):** It maintains minimal mean bias (`-0.093 MW`) and tracks short-term weather/seasonal shifts cleanly within a regime (`Saturday 3.81%`), but loses across weekend/weekday and holiday transitions, and degrades further (`18.653 MW`) when issued at `D-1 12:00` because evening hours `13:00–23:00` must fall back to `D-2`.
4. **Why `prev_week_same_hour` (`19.144 MW`) and `seasonal_naive_4wk_avg` (`24.851 MW`) trail:** A 7-day lag introduces weather drift and misses floating holidays; averaging 4 weeks backward introduces severe lag during rapid seasonal ramps (`Oct–Dec` and `Feb–Apr`), yielding negative MBE (`-1.330 MW`).
5. **Why `naive_persistence` fails (`73.010 MW` at `23:00`, `58.592 MW` at `12:00`):** Holding a single origin hour constant ignores the `~212 MW` diurnal swing between `03:00` (`308 MW`) and `19:00` (`520 MW`).

---

## 3. Diagnostic Visualizations

![Actual vs Predicted](figures/11_baseline_actual_vs_predicted.png)
![Hourly Errors](figures/12_baseline_hourly_errors.png)
![Residual Distributions](figures/14_baseline_residual_distributions.png)

### Hourly Error Observations
- Across the diurnal cycle, `seasonal_naive_daytype` keeps MAE between **`12.9 MW` (`03:00`)** and **`19.8 MW` (`19:00` evening peak)** and MAPE between **`3.06%` (`08:00`)** and **`4.28%` (`02:00`)**.
- Absolute MW errors peak sharply during the **evening peak window (`18:00–21:00`)** across all non-trivial baselines (`18.0–19.8 MW` for `seasonal_naive_daytype`, `20.7–23.2 MW` for `prev_day_same_hour`, `23.3–26.2 MW` for `prev_week_same_hour`), underscoring the value of weather, calendar, and gradient-boosted nonlinear modeling in Phase 04+.

---

## 4. Saved Structured Artifacts
- Holdout Predictions: `data/processed/phase03_baseline_predictions_2025.parquet`
- Metrics Summary JSON: `reports/experiments/phase03_baseline_metrics.json`
- Comparison Tables: `reports/experiments/phase03_baseline_comparison.csv`, `reports/experiments/phase03_baseline_market_cutoff_comparison.csv`, `reports/experiments/phase03_baseline_hourly_metrics.csv`
- Figures: `reports/figures/11_baseline_actual_vs_predicted.png` through `14_baseline_residual_distributions.png`
