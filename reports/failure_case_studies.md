# Failure Case Studies — Phase 08 Error Analysis (`2024` Out-of-Fold CV)

**Model Audited:** `Tuned Exact GBR (Trial #24)` (`DayAheadExpandingCV`, `2024` Out-of-Fold, `issue_hour=23:00`)  
**Holdout Isolation:** `2025` test set untouched (`0` holdout rows inspected)  
**Primary Visual:** `reports/figures/error_analysis/06_worst_forecast_days.png`

---

## 1. Summary Table: Top 12 Worst-Performing Days in `2024`

| Rank | Date | Weekday | Fold / Season | Actual Mean (MW) | Pred Mean (MW) | MAE (MW) | WAPE (%) | MBE (MW) | Max Hour / Err (MW, %) | Daily $\Delta T$ vs `D-1` | Load Jump vs `D-1` | Proven Failure Category |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1 | `2024-07-05` | Fri | F4 / Monsoon | `336.38` | `371.86` | **`35.480`** | `10.55%` | `+35.480` | `18:00` (`+70.35`, `+15.37%`) | `-2.31°C` | `-32.55 MW` | Unpredicted Weather Shock |
| 2 | `2024-07-18` | Thu | F4 / Monsoon | `378.71` | `347.56` | **`31.149`** | `8.23%` | `-31.149` | `19:00` (`-44.19`, `-8.13%`) | `+3.26°C` | `+35.50 MW` | Unpredicted Weather Shock |
| 3 | `2024-09-05` | Thu | F5 / Monsoon | `384.95` | `354.39` | **`30.832`** | `8.01%` | `-30.565` | `19:00` (`-64.08`, `-11.54%`) | `+3.14°C` | `+30.62 MW` | Unpredicted Weather Shock |
| 4 | `2024-07-14` | Sun | F4 / Monsoon | `342.10` | `311.76` | **`30.333`** | `8.87%` | `-30.333` | `21:00` (`-58.95`, `-13.74%`) | `+4.00°C` | `+5.75 MW` | Unpredicted Weather Shock |
| 5 | `2024-06-08` | Sat | F3 / Monsoon | `403.16` | `375.34` | **`27.819`** | `6.90%` | `-27.819` | `20:00` (`-51.95`, `-9.06%`) | `+0.10°C` | `+8.13 MW` | Same-Daytype Saturation Anchor |
| 6 | `2024-11-12` | Tue | F6 / Post-monsoon | `478.13` | `453.40` | **`27.112`** | `5.67%` | `-24.729` | `19:00` (`-69.12`, `-12.24%`) | `+0.20°C` | `+19.87 MW` | Unmeasured Demand Regime Shift |
| 7 | `2024-07-01` | Mon | F4 / Monsoon | `396.55` | `369.49` | **`27.058`** | `6.82%` | `-27.058` | `19:00` (`-51.82`, `-8.86%`) | `+0.48°C` | `+38.51 MW` | Unmeasured Demand Regime Shift |
| 8 | `2024-04-18` | Thu | F2 / Summer | `393.15` | `366.23` | **`26.921`** | `6.85%` | `-26.921` | `14:00` (`-64.64`, `-14.21%`) | `+1.63°C` | `+25.41 MW` | Unmeasured Demand Regime Shift |
| 9 | `2024-11-20` | Wed | F6 / Post-monsoon | `505.07` | `478.82` | **`26.564`** | `5.26%` | `-26.254` | `11:00` (`-43.26`, `-8.43%`) | `-0.12°C` | `+43.11 MW` | Upstream `D-1` Telemetry Gap & Jump |
| 10 | `2024-02-01` | Thu | F1 / Winter | `452.49` | `477.23` | **`24.740`** | `5.47%` | `+24.740` | `20:00` (`+38.85`, `+7.53%`) | `-0.29°C` | `-28.45 MW` | Unmeasured Demand Regime Shift |
| 11 | `2024-06-22` | Sat | F3 / Monsoon | `365.32` | `389.37` | **`24.049`** | `6.58%` | `+24.049` | `21:00` (`+60.32`, `+13.49%`) | `+0.09°C` | `-26.76 MW` | Unmeasured Demand Regime Shift |
| 12 | `2024-06-12` | Wed | F3 / Monsoon | `412.28` | `388.55` | **`23.990`** | `5.82%` | `-23.734` | `15:00` (`-46.69`, `-10.19%`) | `+1.67°C` | `+21.34 MW` | Unmeasured Demand Regime Shift |

---

## 2. Detailed Case Studies (Separating Proven Facts vs. Hypotheses)

### Case Study 1 — Unpredicted Monsoon Weather Shocks (`2024-07-05`, `2024-07-18`, `2024-09-05`, `2024-07-14`)
- **Dates & Errors:** Top 4 worst days of `2024`:
  - **`2024-07-05` (Worst overall day & hour):** Actual `336.38 MW` (peak `474.8 MW`) vs. Predicted `371.86 MW` -> `MAE = 35.48 MW` (`10.55%` WAPE, `MBE = +35.48 MW`), peaking at `18:00` (`457.6 MW` actual vs `527.95 MW` predicted, `+70.35 MW` / `+15.37%`). `seasonal_naive_daytype` also failed heavily (`32.55 MW` MAE).
  - **`2024-07-18`, `2024-09-05`, `2024-07-14`:** Symmetric under-forecasts across all 24 hours (`MAE = 31.15`, `30.83`, `30.33 MW`; `MBE = -31.15`, `-30.57`, `-30.33 MW`), reaching `-64.08 MW` (`-11.54%`) at `2024-09-05 19:00` and `-58.95 MW` (`-13.74%`) at `2024-07-14 21:00`.
- **Proven Contributing Factors:**
  1. On `2024-07-05`, daily mean temperature fell `-2.31°C` below `D-1` (`30.13°C -> 27.82°C`, dropping `-3.4°C` at `18:00` and `-4.8°C` at `21:00`) while humidity rose `64.3% -> 68.4%`. Demand plunged `-32.55 MW` (`368.93 -> 336.38 MW`).
  2. Conversely, `2024-07-18`, `2024-09-05`, and `2024-07-14` saw abrupt warming rebounds of `+3.26°C`, `+3.14°C` (`+5.0°C` at `19:00`), and `+4.00°C` above `D-1`.
  3. Because the operational pipeline strictly excludes day-$D$ weather (`temp_actual_c`) and `Trial #24` relies `92.45%` on relative `D-1`/`D-7` load profiles scaled by `load_issue_roll24_mean_mw` (which still sits at `D-1`'s cool/warm level), the forecast shifts uniformly in the opposite direction of the temperature change.
- **Hypothesis (Not Directly Observed in CSV):**
  - Monsoon convective rainfall/cloud events on `2024-07-05` and sudden clear-sky dry-spell warming on `07-14` / `07-18` / `09-05` altered residential/commercial air-conditioning duty cycles across the feeder footprint.

### Case Study 2 — Same-Daytype Saturation Anchor (`2024-06-08`, Saturday)
- **Date & Error:** `2024-06-08` (Fold 3): Actual `403.16 MW` (peak `583.2 MW`) vs. Predicted `375.34 MW` -> `MAE = 27.82 MW` (`6.90%` WAPE, `MBE = -27.82 MW`), peaking at `20:00` (`573.7 MW` actual vs `521.75 MW` predicted, `-51.95 MW` / `-9.06%`).
- **Proven Contributing Factors:**
  1. `Trial #24` places `30.62%` total impurity importance on `rel_load_latest_same_daytype` (plus `1.24%` on `load_latest_same_daytype_mw`). For Saturday `2024-06-08`, the previous Saturday (`2024-06-01`) had mean `374.83 MW` at `35.39°C`.
  2. Consequently, the model predicted `375.34 MW` (within `0.51 MW` of prior Saturday!), ignoring that preceding Friday `2024-06-07` was sustained at `395.03 MW` (`36.99°C`) and Saturday remained hot (`37.08°C`).
  3. Notice that `hgbr_global_raw_mw` (`24.09 MW` MAE) beat tuned ratio GBR (`27.82 MW` MAE) on this date because raw-MW trees depended less heavily on multiplying by `load_latest_same_daytype` ratio profiles.
- **Hypothesis:**
  - Multi-day pre-monsoon heat buildup in early June kept residential Saturday cooling demand elevated instead of dropping toward spring Saturday habits.

### Case Study 3 — Upstream `D-1` Telemetry Gap & Level Jump (`2024-11-20`, Wednesday)
- **Date & Error:** `2024-11-20` (Fold 6): Actual `505.07 MW` (peak `589.0 MW`) vs. Predicted `478.82 MW` (`naive` `461.96 MW`) -> `MAE = 26.56 MW` (`5.26%` WAPE, `MBE = -26.25 MW`), worst at `11:00` (`513.1 MW` actual vs `469.84 MW` predicted, `-43.26 MW` / `-8.43%`). Temperature barely changed (`23.39°C -> 23.28°C`, `-0.12°C`).
- **Proven Contributing Factors:**
  1. `D-1` (`2024-11-19`) contained one of only three `2024` missing-data intervals (`15:00`, `16:00`, `17:00` — `3` hours with `demand_mw_raw = NaN`, causally imputed as `427.9`, `431.7`, `443.5 MW`).
  2. Observed morning/early afternoon demand on `2024-11-19` was also unusually depressed (`435.7–466.9 MW` during `07:00–13:00`, lowering `load_issue_roll24_mean_mw` to `461.96 MW` vs `490.57 MW` a week prior on `2024-11-13`).
  3. On `2024-11-20`, morning and peak demand recovered by `+43.11 MW` (`505.07 MW`), leaving ratio forecasts anchored near depressed `D-1`/`D-7` levels (`478.82 MW`). Across all `10` hours in `2024` where `prev_day_imputed == True`, model error elevated to `16.98 MW` (`+47.0%` above overall `11.55 MW`).
- **Hypothesis:**
  - Upstream feeder maintenance, partial outage, or load shedding accompanied the `15:00–17:00` SCADA telemetry drop on `2024-11-19`, temporarily suppressing `D-1` regional demand before normal operation resumed on `2024-11-20`.

### Case Study 4 — Holiday Abstraction & Next-Day Rebound (`2024-03-25` & `2024-03-26`, plus `2024-10-12` & `2024-12-25`)
- **Dates & Errors:** Although absent from the Top 12 by raw MAE (`< 23.99 MW`), holidays exhibit the **worst WAPE (`3.893%`, vs `2.791%` regular)** and opposite directional biases:
  - **`2024-03-25` (Holi, Monday):** Actual `345.44 MW` vs. Predicted `367.51 MW` (`MAE = 23.11 MW`, **`WAPE = 6.69%`**, `MBE = +22.08 MW`). Still improved `+74.8%` over `seasonal_naive_daytype` (`91.61 MW` MAE).
  - **`2024-03-26` (Day-After-Holi, Tuesday):** Actual `388.10 MW` vs. Predicted `367.17 MW` (`MAE = 21.49 MW`, `WAPE = 5.54%`, **`MBE = -20.93 MW`**, peak error `-68.39 MW` at `20:00`).
  - **`2024-10-12` (Dussehra, Saturday):** Actual `352.24 MW` vs. Predicted `373.87 MW` (`MAE = 22.16 MW`, `WAPE = 6.29%`, `MBE = +21.64 MW`, max `-44.46 MW`).
  - **`2024-12-25` (Christmas, Wednesday):** Actual `458.89 MW` vs. Predicted `470.44 MW` (`MAE = 20.40 MW`, `WAPE = 4.45%`, `MBE = +11.54 MW`).
  - Conversely, **`2024-04-11`** (`MAE = 6.97 MW`, `MBE = -4.71 MW`) and **`2024-08-15`** (`MAE = 7.58 MW`, `MBE = +1.98 MW`) performed strongly.
- **Proven Contributing Factors:**
  1. `is_holiday` is a single binary `0/1` feature (`0.32%` model importance), forcing GBDT to predict an average holiday discount (~9%), whereas actual commercial/industrial curtailment differs sharply between nationwide festivals (`Holi`, `Dussehra`) and lighter public holidays (`2024-04-11`, `2024-08-15`).
  2. On **`Day-After-Holiday`** (`n=192h`, `MAE = 14.06 MW`, `MBE = -6.07 MW`, peaking on `2024-03-26` at `-20.93 MW` and `2024-11-01` post-Diwali at `-17.49 MW`), `load_issue_roll24_mean_mw` inherits the depressed holiday mean (`345.44 MW` on `03-25`), pulling next-day reconstructed predictions downward.
- **Hypothesis:**
  - Multi-day extended leave around Holi, Dussehra, and Christmas alters commercial morning pickup more steeply than single-day civic holidays.

### Case Study 5 — Unmeasured Non-Weather Demand Regime Shifts (`2024-11-12`, `2024-07-01`, `2024-04-18`, `2024-02-01`, `2024-06-22`)
- **Dates & Errors:** Six of the Top 12 worst days exhibited large `±20–39 MW` daily level jumps despite modest daily temperature changes (`|ΔT| <= 1.67°C`) and `is_holiday == 0`:
  - **`2024-11-12` (Tue):** `00:00–07:00` tracked closely (`-6.26` to `+10.26 MW`), then afternoon/evening (`12:00–23:00`) surged `+24` to `+69.12 MW` above prediction (`564.7 MW` at `19:00` when localized `19:00` temperature jumped `+3.2°C` vs `D-1`, though daily mean `ΔT = +0.20°C`).
  - **`2024-07-01` (Mon):** Post-weekend Monday surge of `+38.51 MW` over Sunday (`358.04 -> 396.55 MW`, `MBE = -27.06 MW`) at `+0.48°C` daily `ΔT`; `naive` (`19.42 MW` MAE) beat GBDT (`27.06 MW` MAE) because GBDT under-weighted the Sunday-to-Monday weekday transition relative to `D-1` level.
  - **`2024-02-01` (Thu)** & **`2024-06-22` (Sat):** Clean `D-1` and `|ΔT| < 0.30°C` yet daily demand dropped `-28.45 MW` (`480.93 -> 452.49 MW`, `MBE = +24.74 MW`) and `-26.76 MW` (`392.08 -> 365.32 MW`, `MBE = +24.05 MW`), respectively.
- **Proven Contributing Factors:**
  1. Strong intra-day residual autocorrelation (`lag_1h = 0.8131`, `lag_2h = 0.7120`, `lag_3h = 0.6164`) proves that once a day enters a shifted base-level regime after `00:00`, a static `D-1 23:00` day-ahead model cannot course-correct until the next issue cycle (`lag_24h = -0.0471`).
  2. Across all `8,774` observed hours, `abs_error_mw` correlates more strongly with `|y_t - y_{t-24}|` (`r = 0.445`) than with any meteorological delta (`r = 0.128`), confirming that unforecastable `24h` base shifts are the dominant barrier on non-weather days.
- **Hypotheses (Require External Operational Data to Verify):**
  - Unrecorded rural/agricultural rotary feeder rostering (especially November post-monsoon winter sowing / Feb irrigation shifts), unscheduled industrial shutdowns or startups, regional events not flagged in `is_holiday`, or transient cloud/wind shifts uncaptured by hourly station temperature and humidity alone.

![Worst Forecast Days and Case Studies](figures/error_analysis/06_worst_forecast_days.png)
