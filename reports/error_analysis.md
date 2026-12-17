# Error Analysis Report — Phase 08 ("When Do We Fail, and Why?")

**Model Evaluated:** `Tuned Exact GBR (Trial #24)` (`Phase 07` best configuration, ratio target)  
**Evaluation Dataset:** `2024` Out-of-Fold `DayAheadExpandingCV` (`8,774` genuinely observed hourly intervals across `366` days / `6` seasonal folds; `10` imputed hours excluded from evaluation metrics; **`2025` final holdout strictly untouched**)  
**Forecast Origin:** `issue_hour = 23:00` (`D-1 23:00` predicting `00:00..23:00` of Day `D`, i.e., `h = 1..24` ahead)  
**Companion Deliverables:**
- Forensic Day-by-Day Case Studies: [failure_case_studies.md](failure_case_studies.md)
- Model Limitations & Root-Cause Synthesis: [model_limitations.md](model_limitations.md)
- Error Visualization Directory: `reports/figures/error_analysis/` (`7` diagnostic charts)

---

## 1. Executive Summary & Overall Error Distribution

| Metric | Overall (`n=8,774h`) | Notes & Sign Convention |
|---|---:|---|
| **MAE (MW)** | **`11.554`** | Down `-25.59%` vs `seasonal_naive_daytype` (`15.527 MW`) |
| **RMSE (MW)** | **`15.086`** | Sensitivity to multi-hour `40–70 MW` regime tails |
| **WAPE (%)** | **`2.820%`** | Demand-weighted percentage error across `2024` |
| **MAPE (%)** | **`2.820%`** | Observed minimum demand `>= 188 MW` (nonzero) |
| **MBE (MW)** | **`-2.314`** | `pred - actual`; persistent slight under-forecasting bias |
| **Median Error (MW)** | `-1.810` | Skewness `-0.157`, excess kurtosis `+0.884` |
| **Abs Error Quantiles (`P50 / P75 / P90 / P95 / P99 / Max`)** | `9.15 / 16.36 / 24.70 / 30.79 / 43.16 / 70.35 MW` | `490` hours (`5.58%`) have `\|err\| >= 30 MW`; `136` hours (`1.55%`) `>= 40 MW` |
| **Residual Autocorrelation (`Lag 1h / 2h / 3h / 24h / 168h`)** | `0.8131 / 0.7120 / 0.6164 / -0.0471 / +0.0046` | Errors persist strongly within the locked `24h` window (`r_1h=0.81`), then reset next day |

**Core Answer ("When do we fail, and why?"):**  
`Trial #24` succeeds (`7.33–8.75 MW` MAE) during calm overnight/morning hours when `D` resembles `D-1`, but fails systematically under **four verified operational failure regimes**:
1. **Unpredicted Weather Shocks (`58.09%` of `>= 40 MW` errors):** Because Day-$D$ weather is unavailable at `D-1 23:00` and `92.45%` of split weight sits on `D-1`/`D-7` relative load shape ratios anchored to `load_issue_roll24_mean_mw`, sudden cooling (`<=-2.5°C`) causes `+4.30 MW` over-forecasting and warming (`>+2.5°C`) causes **`-12.63 MW` under-forecasting** (`MAE = 17.18 MW`).
2. **Extreme Evening Peaks (`18:00–22:00`, `h=19..22`, Load `>= P95`):** Error doubles from night trough (`7.90 MW`) to evening peak (**`16.67 MW` at `19:00 / h=20`**, `MBE = -6.64 MW`) and reaches **`19.24 MW` (`MBE = -16.46 MW`)** on hours `>= P95` (`540.4 MW`).
3. **Holiday Abstraction & Day-After-Holiday Rebounds:** Binary `is_holiday` yields **`+10.54 MW` MBE** (`3.893%` WAPE, worst relative error) on festivals like Holi/Dussehra while dragging **Day-After-Holiday** predictions down by **`-6.07 MW` MBE** (`MAE = 14.06 MW`) due to depressed `D-1` holiday baselines.
4. **Non-Weather `24h` Base Shifts & Upstream `D-1` Telemetry Gaps:** `>= P95` `24h` load jumps (`>= 43.6 MW`) escalate MAE to **`25.05 MW`** (`r = 0.445` with `abs_err`), and hours following `D-1` missing telemetry (`prev_day_imputed == True`) rise `+47.0%` to **`16.98 MW`** (e.g., `2024-11-20` MAE `26.56 MW`).

![Residual Time Series](figures/error_analysis/01_residual_timeseries.png)
![Actual vs Predicted Demand](figures/error_analysis/02_actual_vs_predicted_demand.png)

---

## 2. Error by Forecast Horizon (`h = 1..24`) & Hour of Day (`0..23`)

Under `DEFAULT_ISSUE_HOUR = 23:00`, horizon `h` maps 1-to-1 to target hour `h - 1` (`00:00..23:00`). Complete horizon table saved in `reports/experiments/phase08_error_by_horizon.csv`:

| Horizon Window (`Hour`) | n | Mean Load (MW) | MAE (MW) | RMSE (MW) | WAPE (%) | MBE (MW) | Max AbsErr (MW) | Naive MAE (MW) | Gain vs Naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`h=1..4` (`00:00–03:00`)** | `1,461` | `322.5` | **`7.33–8.30`** | `9.48–10.48` | `2.35–2.49%` | `-1.26` to `+1.20` | `36.44` | `12.66–14.47` | **`+40.2–42.6%`** |
| **`h=5..8` (`04:00–07:00`)** | `1,462` | `363.2` | `7.99–10.45` | `10.20–13.24` | `2.53–2.56%` | `-1.66` to `-0.15` | `47.46` | `13.01–14.80` | `+29.3–38.6%` |
| **`h=9..12` (`08:00–11:00`)** | `1,462` | `426.8` | `11.60–11.98` | `14.41–15.20` | `2.71–2.82%` | `-3.49` to `-2.69` | `46.12` | `15.44–15.77` | `+23.5–26.4%` |
| **`h=13..18` (`12:00–17:00`)** | `2,193` | `418.7` | `11.69–12.61` | `15.11–15.69` | `2.79–2.95%` | `-2.77` to `-1.50` | `64.64` | `14.52–16.27` | `+15.2–25.9%` |
| **`h=19` (`18:00`)** | `366` | `496.84` | `16.353` | `20.430` | **`3.291%`** | `-4.359` | **`70.347`** | `19.590` | `+16.5%` |
| **`h=20` (`19:00` Worst)** | `366` | `519.77` | **`16.665`** | **`20.785`** | `3.206%` | **`-6.637`** | `69.123` | `18.977` | **`+12.2%`** |
| **`h=21` (`20:00`)** | `366` | `518.42` | `16.303` | `20.713` | `3.145%` | `-5.426` | `68.386` | `19.715` | `+17.3%` |
| **`h=22` (`21:00`)** | `366` | `497.53` | `15.793` | `20.526` | `3.174%` | `-4.728` | `65.511` | `20.069` | `+21.3%` |
| **`h=23..24` (`22:00–23:00`)** | `730` | `418.2` | `11.73–12.56` | `14.95–16.47` | `2.82–3.01%` | `-3.19` to `-2.18` | `68.829` | `15.00–16.47` | `+21.8–23.8%` |

- **Key Pattern:** Rather than smooth monotonic growth across `1..24`, error is **bimodally peaked at horizons `h=19..22` (`18:00–21:00`)** where longer forecast lead time collides with the steep residential evening cooling/lighting surge (`496.8–519.8 MW`). At **`h=20` (`19:00`)**, advantage over `seasonal_naive_daytype` narrows to just `+12.18%`.

![Error by Hour and Horizon Heatmaps](figures/error_analysis/03_error_by_hour_heatmap.png)

---

## 3. Error by Day of Week, Weekend & Holiday Status

| Segment | n | Mean Load (MW) | MAE (MW) | RMSE (MW) | WAPE (%) | MBE (MW) | P95 AbsErr (MW) | Max AbsErr (MW) | Gain vs Naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Weekday (`Mon–Fri`)** | `6,278` | `413.81` | `11.789` | `15.414` | `2.849%` | `-2.081` | `31.735` | `70.347` | `+19.72%` |
| **Weekend (`Sat–Sun`)** | `2,496` | `399.27` | **`10.962`** | `14.227` | `2.745%` | `-2.902` | `28.910` | `60.324` | **`+37.87%`** |
| **Regular Day** | `8,198` | `410.19` | `11.450` | `14.982` | `2.791%` | `-2.510` | `30.616` | `70.347` | — |
| **Day-Before-Holiday** | `192` | `414.15` | **`10.355`** | `13.318` | **`2.500%`** | `-3.052` | `26.512` | `38.995` | — |
| **Holiday (`is_holiday=1`)** | `192` | `377.41` | **`14.692`** | **`18.215`** | **`3.893%`** | **`+10.538`** | `35.028` | `44.463` | Large gains vs naive (`~61–77%` except Jan 26) |
| **Day-After-Holiday** | `192` | `415.20` | **`14.056`** | `17.719` | `3.385%` | **`-6.068`** | `34.016` | `68.386` | — |

- **Weekday Variation:** Friday (`12.235 MW` MAE; influenced by `2024-07-05` & `06-14`), Monday (`11.871 MW`), and Tuesday (`11.869 MW`, **`MBE = -4.128 MW`**) exhibit higher weekday errors; Sunday (`10.751 MW` MAE, `39.48%` improvement over naive `17.764 MW`) is most accurate.
- **Individual `2024` Holiday Disparity:** `2024-03-25` Holi (`MAE=23.11 MW`, `WAPE=6.69%`, `MBE=+22.08 MW`), `2024-10-12` Dussehra (`22.16 MW`, `6.29%`, `+21.64 MW`), and `2024-12-25` Christmas (`20.40 MW`, `+11.54 MW`) contrast sharply with `2024-04-11` (`6.97 MW`, `-4.71 MW` MBE) and `2024-08-15` (`7.58 MW`, `+1.98 MW`), proving binary `is_holiday` cannot resolve festival-specific load reductions.

![Error by Weekday and Holidays](figures/error_analysis/04_error_by_weekday_and_holidays.png)

---

## 4. Error by Month, Season, Expanding Fold & Distribution Shift

| Month (`2024`) | Mean `2023` (MW) | Mean `2024` (MW) | YoY Shift | MAE (MW) | RMSE (MW) | WAPE (%) | MBE (MW) | Max AbsErr | Fold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Jan** | `451.19` | `478.73` | `+6.10%` | `11.326` | `14.232` | **`2.366%`** | `-3.556` | `43.58` | F1 (`11.486`) |
| **Feb** | `433.77` | `447.30` | `+3.12%` | `11.657` | `14.730` | `2.606%` | `-0.452` | `47.63` | F1 (`11.486`) |
| **Mar** | `373.69` | `392.35` | `+4.99%` | `11.059` | `14.679` | `2.819%` | `+2.647` | `68.39` | F2 (`11.180`) |
| **Apr** | `348.38` | `366.75` | `+5.27%` | `11.305` | `14.708` | `3.083%` | `-4.623` | `64.64` | F2 (`11.180`) |
| **May** | `364.09` | `379.14` | `+4.13%` | `11.127` | `14.502` | `2.935%` | `-3.670` | `56.16` | F3 (`11.467`) |
| **Jun** | `366.29` | `384.43` | `+4.95%` | `11.817` | `15.633` | `3.074%` | `-2.139` | `60.32` | F3 (`11.467`) |
| **Jul (Worst Rel.)** | `343.27` | `360.93` | `+5.14%` | **`13.578`** | **`17.703`** | **`3.762%`** | **`-4.289`** | **`70.35`** | F4 (`11.691`) |
| **Aug (Lowest MAE)** | `331.62` | `348.47` | `+5.08%` | **`9.805`** | `13.546` | `2.814%` | `-0.771` | `64.87` | F4 (`11.691`) |
| **Sep** | `353.09` | `377.48` | **`+6.91%`** | `11.343` | `14.893` | `3.005%` | `-4.342` | `64.08` | F5 (`10.734`) |
| **Oct** | `403.07` | `409.55` | `+1.61%` | `10.145` | **`13.066`** | `2.477%` | `+0.561` | `44.46` | F5 (`10.734`) |
| **Nov** | `448.58` | `474.08` | `+5.68%` | `12.687` | `16.653` | `2.676%` | `-4.180` | `69.12` | F6 (`12.764`) |
| **Dec (High MW)** | `475.18` | `498.40` | `+4.89%` | `12.839` | `16.102` | `2.576%` | `-3.052` | `56.92` | F6 (`12.764`) |

- **Seasonal Hierarchy:** By **WAPE**, **Monsoon (`3.165%`, `MAE = 11.637 MW`)** is most volatile — driven specifically by **July (`3.762%` WAPE, `13.578 MW` MAE)** storm transitions. By **raw MW**, **Winter (`11.946 MW`, `2.513%` WAPE)** and **Fold 6 Nov–Dec (`12.764 MW` MAE, `MBE = -3.606 MW`)** are highest because elevated winter peaks (`up to 631.6 MW`) amplify both trend lag and peak compression.
- **Distribution Shift & Peak Exceedance:** Every `2024` month grew `+1.61%` to `+6.91%` YoY over `2023`. In Fold 1 (missing Jan `2023` training history) and Fold 6 (record `631.6 MW` winter peaks), **ratio normalization** prevents raw-MW extrapolation failure (`11.49` vs `12.31 MW` in Fold 1; `12.76` vs `13.33 MW` in Fold 6), yet even ratio GBR still incurs **`-40.31 MW` MBE** across the `n=3` hours where `actual_mw > load_hist_expanding_peak_mw`.

![Monthly Error and Demand Regime Comparison](figures/error_analysis/05_error_by_month_and_season.png)

---

## 5. Demand Regimes, Spikes, Weather Shocks & Data Quality

| Diagnostic Slice | n | Mean Load (MW) | MAE (MW) | RMSE (MW) | WAPE (%) | MBE (MW) | P95 AbsErr (MW) | Max AbsErr (MW) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low Demand (`<= P10 = 265.83 MW`)** | `878` | `235.97` | **`7.041`** | `9.012` | `2.984%` | **`+0.253`** | `17.535` | `33.055` |
| **Mid-Range (`P10–P90`)** | `7,016` | `414.40` | `11.366` | `14.646` | **`2.743%`** | `-1.202` | `29.583` | `70.347` |
| **High Peak (`P90–P95: 513.8–540.4 MW`)** | `440` | `525.80` | `15.865` | `19.828` | `3.017%` | **`-11.035`** | `38.795` | `68.829` |
| **Extreme Peak (`>= P95 = 540.40 MW`)** | `440` | `564.77` | **`19.243`** | **`23.713`** | **`3.407%`** | **`-16.460`** | **`44.161`** | `69.123` |
| **Night Trough (`01:00–05:00`)** | `1,828` | `320.98` | `7.896` | `10.181` | `2.460%` | `+0.015` | `20.276` | `35.840` |
| **Morning Ramp (`07:00–10:00`)** | `1,462` | `422.96` | `11.393` | `14.266` | `2.694%` | `-2.423` | `27.499` | `47.457` |
| **Evening Peak (`18:00–22:00`)** | `1,829` | `495.78` | **`15.536`** | `19.856` | `3.134%` | **`-4.869`** | `40.507` | `70.347` |
| **Large 24h Load Jump (`>= 43.60 MW`)** | `441` | `460.45` | **`25.049`** | **`29.124`** | **`5.440%`** | `-4.346` | **`51.820`** | `70.347` |
| **Normal 24h Change (`< 43.60 MW`)** | `8,333` | `406.99` | `10.840` | `13.955` | `2.663%` | `-2.207` | `28.311` | `58.949` |
| **Large 1h Ramp (`>= 63.84 MW`)** | `439` | `408.71` | `13.674` | `17.693` | `3.346%` | `-4.368` | `37.314` | `65.511` |
| **Prev-Day Had Imputed Hours** | `10` | `394.44` | **`16.984`** | `19.049` | **`4.306%`** | `-6.508` | `31.769` | `31.954` |
| **`Phase01` Low IQR Outliers** | `10` | `193.57` | **`8.347`** | `10.137` | `4.312%` | `+7.432` | `17.290` | `18.773` |
| **Cooling Shock (`T_D - T_{D-1} <= -2.5°C`)** | `483` | `410.94` | `13.090` | `17.163` | `3.185%` | **`+4.298`** | `35.274` | `70.347` |
| **Calm Weather (`\|ΔT\| <= 1.0°C`)** | `4,398` | `408.47` | `10.939` | `14.189` | `2.678%` | `-2.112` | `28.458` | `68.829` |
| **Warming Shock (`T_D - T_{D-1} > +2.5°C`)** | `387` | `408.46` | **`17.183`** | **`21.564`** | **`4.207%`** | **`-12.626`** | **`41.944`** | `69.123` |

---

## 6. Quantitative Attribution of Severe Failures

Hierarchically classifying every extreme miss (`|error_mw| >= 30 MW` and `>= 40 MW`) into mutually exclusive structural drivers (`reports/experiments/phase08_extreme_error_attribution.csv`):

| Mutually Exclusive Failure Bucket (Priority Order) | `\|Err\| >= 30 MW` (`n=490h`) | `\|Err\| >= 40 MW` (`n=136h`) | Diagnostic Verification Status |
|---|---:|---:|---|
| 1. Holiday / Day-After-Holiday | `34` (`6.94%`) | `5` (`3.68%`) | **Proven:** Binary calendar & `D-1` holiday mean lag |
| 2. Upstream `D-1` Imputed Gap (`prev_day_imputed`) | `2` (`0.41%`) | `0` (`0.00%`) | **Proven:** Directly adjacent to missing CSV telemetry |
| 3. **Unpredicted Weather Shock (`\|T_D - T_{D-1}\| >= 1.5°C`)** | **`229` (`46.73%`)** | **`79` (`58.09%`)** | **Proven:** Missing Day-$D$ NWP weather forecast |
| 4. Large `24h` Load Shift (`>= P95`) w/o Holiday or `ΔT` | `56` (`11.43%`) | `23` (`16.91%`) | **Proven shift / Unmeasured driver:** Non-weather regime change |
| 5. Extreme Evening Peak (`>= P90` Load) | `67` (`13.67%`) | `19` (`13.97%`) | **Proven:** Tree-leaf ratio compression at evening peak |
| 6. Unexplained Remaining Variance | `102` (`20.82%`) | `10` (`7.35%`) | Residual stochastic/operational variance |

![Residual Distribution and Driver Attribution](figures/error_analysis/07_error_distribution_and_drivers.png)

---

## 7. Saved Phase 08 Outputs (`2025` Holdout Strictly Untouched)
- **Narrative Reports:** [error_analysis.md](error_analysis.md), [failure_case_studies.md](failure_case_studies.md), [model_limitations.md](model_limitations.md)
- **Error Visualization Directory (`reports/figures/error_analysis/`):** `01_residual_timeseries.png` through `07_error_distribution_and_drivers.png`
- **Structured Tables:** `reports/experiments/phase08_*.csv` (`19` tables) and `reports/experiments/phase08_error_summary.json`
- **Module & Tests:** `src/evaluation/error_analysis.py`, `scripts/run_phase08_error_analysis.py`, `tests/test_error_analysis.py` (`2/2 OK`)
