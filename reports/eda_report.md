# Exploratory Data Analysis Report — Regional Hourly Electricity Demand (2023–2025)

**Dataset:** `data/processed/regional_demand_hourly_clean.parquet` (derived causally from `data/raw/regional_demand_hourly.csv`)
**Coverage:** `2023-01-01 00:00:00+05:30` to `2025-12-31 23:00:00+05:30` (`26,304` hourly rows; `26,252` observed raw rows, `52` causally imputed rows)
**Methodological Guardrails:** Zero forecasting models were trained in Phase 02. All relationships with external variables (`temperature_c`, `humidity_pct`, `is_holiday`) are reported as empirical associations without causal claims.

---

## 1. Overall Demand Distribution & Long-Term Growth Trend

| Metric (Observed Hours, `N = 26,252`) | Value |
|---|---:|
| Mean Demand | `410.09 MW` |
| Standard Deviation | `89.54 MW` |
| Minimum Demand | `169.40 MW` |
| 5th Percentile (`P05`) | `237.60 MW` |
| 25th Percentile (`Q25`) | `362.30 MW` |
| Median (`Q50`) | `418.50 MW` |
| 75th Percentile (`Q75`) | `471.60 MW` |
| 95th Percentile (`P95`) | `544.60 MW` |
| 99th Percentile (`P99`) | `592.55 MW` |
| Maximum Demand | `675.00 MW` |
| Interquartile Range (`IQR`) | `109.30 MW` |
| Skewness / Excess Kurtosis | `-0.366` / `-0.256` |
| Overall Load Factor (`Mean / Max`) | `0.6075` |
| Peak-to-Min Ratio | `3.985` |

### Yearly Trend & Distribution Shift (`2023 -> 2025`)

| Year | Observed Hours | Mean (MW) | Std (MW) | Min (MW) | Max (MW) | YoY Mean Growth |
|---|---:|---:|---:|---:|---:|---:|
| `2023` | `8,733` | `390.83` | `83.79` | `169.4` | `604.2` | — |
| `2024` | `8,774` | `409.67` | `87.65` | `188.6` | `631.6` | `+4.82%` |
| `2025` | `8,745` | `429.73` | `92.72` | `192.2` | `675.0` | `+4.90%` |

![Complete Time Series](figures/01_complete_timeseries.png)
![Demand Distribution](figures/02_demand_distribution.png)

**Analytical Interpretation:**
- The demand distribution is moderately left-skewed (`-0.366`) with a distinct lower shoulder around `~230–260 MW` driven by overnight off-peak hours during summer and monsoon.
- Demand exhibits sustained secular growth (`+9.95%` cumulative mean increase from `2023` to `2025`). Crucially for Phase 04 modeling, the `2025` peak (`675.0 MW`) exceeds the `2023–2024` training ceiling (`631.6 MW`) by `43.4 MW`, meaning standard tree/GBDT models predicting raw MW levels will systematically clip unseen 2025 peaks unless the target is normalized or detrended.

---

## 2. Hourly, Daily, Weekly & Seasonal Load Patterns

### 2.1 Hourly Diurnal Shape & Dispersion
- **Overnight Trough:** Mean demand bottoms out at `03:00` (`308.16 MW`, median `265.85 MW`, min `169.40 MW`).
- **Morning Ramp & Midday Plateau:** Demand rises rapidly between `05:00` (`345.95 MW`) and `08:00` (`427.44 MW`), remains relatively steady through `13:00` (`419.62 MW`), and dips modestly around `15:00` (`408.37 MW`).
- **Evening Peak:** A steep evening ramp from `16:00` (`412.88 MW`) peaks at **`19:00` (`520.34 MW`)** and **`20:00` (`519.11 MW`)**, staying elevated at `21:00` (`497.67 MW`).
- **Hourly Dispersion:** Box plots show the widest variance overnight (`00:00–05:00`, `std ~ 93.4–94.8 MW`) because winter agricultural irrigation keeps winter nights above `430 MW` while summer/monsoon nights fall below `260 MW`. Midday afternoon hours (`14:00–17:00`) have the lowest variance (`std ~ 30.8–40.6 MW`).

![Hourly and Seasonal Profiles](figures/03_hourly_and_seasonal_profiles.png)
![Boxplots by Hour and Weekday](figures/04_boxplots_hour_and_weekday.png)

### 2.2 Daily Dynamics & Weekly Cycle (Weekday vs. Weekend)

| Day Type | Mean Demand (MW) | Difference vs. Non-Holiday Weekday |
|---|---:|---:|
| Weekday (Mon–Fri, non-holiday) | `415.73` | Baseline |
| Saturday (non-holiday) | `407.15` | `-2.07%` |
| Sunday (non-holiday) | `389.92` | `-6.21%` |
| Weekend Combined (non-holiday) | `398.51` | `-4.14%` |

- Across `2023–2025`, daily mean demand ranges from `277.62 MW` to `555.82 MW` (`mean daily load factor = 0.7644`, range `0.6564–0.8850`), with an average day-over-day absolute change of `13.87 MW`.
- Monday–Friday show virtually identical distributions (`mean` `413.95–415.76 MW`), while Saturday dips slightly and Sunday drops cleanly across all daytime and evening hours.

### 2.3 Monthly & Seasonal Behavior

| Season | Months | Observed Hours | Mean (MW) | Std (MW) | Min (MW) | Max (MW) | Mean Temp (°C) | Mean Humidity (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Winter** | Dec–Feb | `6,502` | `476.01` | `51.90` | `330.6` | `675.0` | `17.88` | `54.55` |
| **Summer** | Mar–May | `6,600` | `380.97` | `84.84` | `182.8` | `634.2` | `29.53` | `31.49` |
| **Monsoon** | Jun–Sep | `8,771` | `365.92` | `90.21` | `169.4` | `651.5` | `30.48` | `66.40` |
| **Post-monsoon** | Oct–Nov | `4,379` | `444.57` | `64.01` | `247.6` | `644.5` | `23.20` | `55.11` |

![Weekly and Monthly Profiles](figures/05_weekday_and_monthly_profiles.png)

**Analytical Interpretation:**
- Monthly demand follows a strongly **bimodal** pattern dominated by **Winter** (`Dec 499.62 MW`, `Jan 476.89 MW`, `Nov 472.84 MW`) due to rabi-season agricultural pumping and cold-morning demand, with a secondary warm crest in **May–June (`382.70–387.27 MW`)** before **August (`346.76 MW`)** reaches the annual trough.

---

## 3. Time-Series Structure: MSTL Decomposition & ACF/PACF

### 3.1 MSTL Decomposition (`periods = [24, 168]`)
- Component standard deviations (`total = 89.57 MW`):
  - `24h` diurnal seasonality: `std = 69.92 MW` (`60.93%` variance share)
  - Trend component: `std = 54.12 MW` (`36.50%` variance share)
  - `168h` weekly seasonality: `std = 9.77 MW` (`1.19%` variance share)
  - Residual / remainder: `std = 12.44 MW` (`1.93%` variance share) *(shares reflect `Var(component)/Var(observed)` and need not sum strictly to 100% under slight inter-component covariance).*
- Inspecting the 6-week spring 2024 window highlights sharp negative residual anomalies precisely on public holidays (`25 Mar 2024` and `11 Apr 2024`), showing that fixed weekly seasonality cannot capture calendar holidays.

![MSTL Decomposition](figures/06_mstl_decomposition.png)

### 3.2 Autocorrelation & Partial Autocorrelation (Lags `1–192 h`)
- **ACF** stays remarkably strong across exact 24-hour multiples: `lag 24h = 0.9684`, `lag 48h = 0.9588`, `lag 72h = 0.9555`, `lag 168h = 0.9532`, and `lag 192h = 0.9401` (vs. 95% white-noise bound `±0.0121`).
- **PACF** exhibits strong immediate autoregressive correlation at `lag 1h` (`0.9410`) and `lag 2h` (`-0.7664`)—unavailable in day-ahead forecasting—along with significant seasonal partial autocorrelations at `24h` (`-0.0550`), `48h` (`0.0546`), `72h` (`0.0616`), and `168h` (`0.0448`).

![ACF and PACF](figures/07_acf_pacf.png)

---

## 4. Peak Demand & Minimum Demand Regimes

- **Peak Threshold (`P95`):** `>= 544.60 MW` (`top 5%` of observed hours).
  - **Seasonality of Peaks:** `643` hours in Winter (`Dec = 372`, `Jan = 198`, `Feb = 73`), `252` in Post-monsoon (`Nov = 201`, `Oct = 51`), `239` in Monsoon (dominated by pre-rain June heatwaves: `Jun = 153`), and `180` in Summer (`May = 133`).
  - **Hours of Peaks:** Concentrated overwhelmingly between **`18:00` and `23:00`** (`18h=138`, `19h=280`, `20h=322`, `21h=265`, `22h=206`, `23h=68`).
  - **Absolute Peak:** `675.0 MW` on `2025-12-29 21:00` (`14.8 °C`, Monday, Winter); second highest `674.7 MW` on `2025-12-31 21:00`. Summer/June heatwave peak reached `651.5 MW` on `2025-06-18 19:00` (`40.6 °C`).
- **Minimum Threshold (`P05`):** `<= 237.60 MW` (`bottom 5%` of observed hours).
  - **Concentration:** Exclusively overnight (`00:00–05:00`, peaking at `03:00` with `386` hours) across April–September (`Aug = 365`, `Jul = 316`, `May = 224`).
  - **Absolute Minimum:** `169.4 MW` on Sunday `2023-08-06 03:00` (`25.7 °C`, `83%` humidity).

![Peak Demand Analysis](figures/08_peak_demand_analysis.png)

---

## 5. External Feature Associations (Non-Causal)

### 5.1 Temperature & Humidity Associations
- **Non-linear U-Curve:** Global linear correlation (`Pearson = -0.1096`, `Spearman = -0.1383`) obscures a clear two-sided response: mean demand is high when cool (`<12 °C`: `469.91 MW`; `12–18 °C`: `455.54 MW`), hits a valley in mild weather (`26–32 °C`: `377.93 MW`), and rises sharply in hot weather (`32–38 °C`: `424.26 MW`; `>=38 °C`: `449.57 MW`).
- **Season-Stratified Co-Variation:** Within **Summer (`r = +0.5435`)** and **Monsoon (`r = +0.5994`)**, temperature correlates strongly and positively with demand; within **Winter (`r = -0.1590`)**, colder hours associate with slightly higher demand.
- **Confounding Caution (Simpson's Paradox):** Filtering to `T >= 30 °C` shows higher unadjusted mean demand when dry (`<35% RH`: `430.63 MW`) than humid (`>=55% RH`: `410.27 MW`), because dry hot hours capture `40–45 °C` May/June afternoons while humid `>=30 °C` hours reflect cooler `30–33 °C` monsoon days. This reinforces why raw bivariate correlations must not be mistaken for causal effects.

### 5.2 Holidays & Post-Holiday Transition
- **Holiday Effect:** Public holidays (`552` hours across `23` days) average `378.36 MW`, which is **`-8.99%`** below non-holiday weekdays (`415.73 MW`).
- **Day-After-Holiday Rebound:** On the calendar day immediately following a holiday (`552` hours), mean demand returns completely to normal (`417.49 MW`). Any day-ahead model relying heavily on `lag_24` without an explicit `prev_day_is_holiday` indicator will systematically under-forecast post-holiday days.

![Exogenous Relationships](figures/09_exogenous_relationships.png)

---

## 6. Outliers and Missing-Interval Distribution

- **Flagged Extremes (`0` Records Deleted):**
  - `109` global IQR-fence flags (`<198.35 MW` or `>635.55 MW`): `31` high-tail winter/June peaks (`24` Winter, `6` Monsoon/June, `1` Post-monsoon) and `78` low-tail overnight summer/monsoon troughs (`11` falling on holidays).
  - `6` hourly Modified Z-score (`|z| > 3.5`) flags: `3` low afternoon points on Independence Day `2023-08-15` (`284.7–362.7 MW`) and `3` intense June 2025 heatwave peaks (`2025-06-03 18:00` at `44.7 °C`, `2025-06-18 19:00` at `40.6 °C`, `2025-06-19 18:00` at `42.4 °C`). All are legitimate grid operating conditions.
- **Missing Intervals (`52` Hours Across `12` Contiguous Blocks):**
  - `27` hours in `2023`, `10` in `2024`, `15` in `2025`; concentrated by month in `May` (`20h`), `Nov` (`8h`), `Jun` (`7h`), `Aug` (`6h`), `Oct` (`5h`), `Apr` (`4h`), and `Dec` (`2h`), distributed across day and night (`1–4` occurrences per hour of day). Zero timestamps are missing from the index and zero blocks cross the `2024/2025` split boundary.

![Outliers and Missing Intervals](figures/10_outliers_and_missing_intervals.png)

---

## 7. Key Takeaways for Feature Engineering & Modeling (Phases 03–05)
1. **Level Normalization for Tree Models:** Address the `~4.9%/yr` growth trend so tree-based models generalize cleanly above `631.6 MW` into `2025` peaks (`675.0 MW`).
2. **Issue-Time-Safe Lags + Holiday Transitions:** Leverage `24h`, `48h`, `168h` lags alongside `is_holiday`, `prev_day_is_holiday`, and `next_day_is_holiday`.
3. **Non-Linear Thermal Interactions:** Include piecewise `CDH` / `HDD` features, thermal interactions with `hour` and `humidity_pct`, and inter-day temperature changes (`ΔT`).
4. **Unbiased Evaluation Mask:** Mask out the `52` `is_demand_imputed` rows when computing test metrics so accuracy reflects observed demand only.
