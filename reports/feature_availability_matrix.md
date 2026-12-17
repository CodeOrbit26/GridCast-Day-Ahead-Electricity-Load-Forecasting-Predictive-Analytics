# Feature Availability Matrix — Day-Ahead Load Forecaster

Machine-readable CSV version: [feature_availability_matrix.csv](feature_availability_matrix.csv)

## Availability Classification Legend
- **`FUTURE_KNOWN_DETERMINISTIC`**: Deterministic calendar/horizon variables known with 100% certainty at forecast issue time $t_{\text{issue}} = (D-1, \text{issue\_hour})$.
- **`HISTORICAL_OBSERVED_PRE_ISSUE`**: Measurements strictly observed at timestamps $\le t_{\text{issue}}$ (never reading from target day $D$ or post-cutoff hours on $D-1$).
- **`BLOCKED_FUTURE_REALIZED`**: Future observations occurring after $t_{\text{issue}}$; strictly excluded from all engineered datasets and verified absent by automated leakage tests.

---

## 1. Included Feature Matrix (`63` Features)

| Feature | Family | Availability | Source | Definition / Issue-Time Rule |
|---|---|---|---|---|
| `hour` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `timestamp.hour (0..23)` |
| `day_of_week` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `timestamp.dayofweek (0..6)` |
| `day_of_month` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `timestamp.day (1..31)` |
| `month` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `timestamp.month (1..12)` |
| `day_of_year` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `timestamp.dayofyear (1..366)` |
| `is_weekend` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `1` if `dayofweek >= 5` else `0` |
| `is_holiday` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `is_holiday` | Deterministic target-day holiday flag |
| `prev_day_is_holiday` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `is_holiday` | Deterministic holiday flag for day $D-1$ |
| `next_day_is_holiday` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `is_holiday` | Deterministic holiday flag for day $D+1$ |
| `season_code` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `0=Winter, 1=Summer, 2=Monsoon, 3=Post-monsoon` |
| `is_season_winter` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `1` if month in `{12, 1, 2}` |
| `is_season_summer` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `1` if month in `{3, 4, 5}` |
| `is_season_monsoon` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `1` if month in `{6, 7, 8, 9}` |
| `is_season_post_monsoon` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `1` if month in `{10, 11}` |
| `forecast_horizon_h` | `A_Calendar` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | Hours elapsed since $t_{\text{issue}}$ (`1..24` at `issue_hour=23`) |
| `hour_sin`, `hour_cos` | `C_Cyclical` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `sin/cos(2π * hour / 24)` |
| `dow_sin`, `dow_cos` | `C_Cyclical` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `sin/cos(2π * day_of_week / 7)` |
| `month_sin`, `month_cos` | `C_Cyclical` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `sin/cos(2π * (month - 1) / 12)` |
| `doy_sin`, `doy_cos` | `C_Cyclical` | `FUTURE_KNOWN_DETERMINISTIC` | `timestamp` | `sin/cos(2π * day_of_year / 365.25)` |
| `load_at_issue_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t_issue)` |
| `load_issue_minus_1h_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t_issue - 1h)` |
| `load_issue_1h_change_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t_issue) - demand_mw(t_issue - 1h)` |
| `load_prev_day_same_hour_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | Latest observed `y(D-k, h) <= t_issue` (`24h` when `issue_hour=23`) |
| `load_lag_48h_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t - 48h)` |
| `load_lag_72h_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t - 72h)` |
| `load_prev_week_same_hour_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t - 168h)` |
| `load_lag_336h_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | `demand_mw(t - 336h)` |
| `load_same_hour_4wk_mean_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | Mean of lags `168h, 336h, 504h, 672h` |
| `load_latest_same_daytype_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | Most recent complete matching day-type `<= t_issue` |
| `load_issue_roll24_{mean,std,min,max}_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | 24h rolling stats ending at `t_issue` |
| `load_issue_roll168_{mean,std,min,max}_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | 168h rolling stats ending at `t_issue` |
| `load_issue_roll30d_peak_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | Rolling 720h max ending at `t_issue` |
| `load_hist_expanding_peak_mw` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | Cumulative expanding max up to `t_issue` |
| `rel_load_{at_issue,prev_day_same_hour,lag_48h,prev_week_same_hour,latest_same_daytype}` | `B_Historical_Load` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `demand_mw` | Lag load divided by `load_issue_roll24_mean_mw` |
| `temp_at_issue_c`, `humidity_at_issue_pct` | `D_External_Weather` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `temperature_c`, `humidity_pct` | Latest weather at `t_issue` |
| `temp_prev_day_same_hour_c`, `humidity_prev_day_same_hour_pct` | `D_External_Weather` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `temperature_c`, `humidity_pct` | Latest same-hour weather `<= t_issue` |
| `temp_lag_168h_c` | `D_External_Weather` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `temperature_c` | `temperature_c(t - 168h)` |
| `temp_issue_roll24_{mean,max,min,range}_c`, `temp_issue_24h_delta_c`, `humidity_issue_roll24_mean_pct` | `D_External_Weather` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `temperature_c`, `humidity_pct` | Pre-issue 24h weather summaries and momentum |
| `cdh_prev_day_same_hour`, `hdd_prev_day_same_hour`, `cdh_issue_roll24_mean`, `cdh_x_humidity_prev_day` | `D_External_Weather` | `HISTORICAL_OBSERVED_PRE_ISSUE` | `temperature_c`, `humidity_pct` | Pre-issue thermal degree hours (`26 °C` / `14 °C` thresholds) & interaction |

---

## 2. Blocked Variables (Explicitly Excluded to Prevent Leakage)

| Blocked Variable | Classification | Reason Excluded |
|---|---|---|
| `demand_mw_t_minus_1h` (`y(t-1h)`) | `BLOCKED_FUTURE_REALIZED` | Reads day-$D$ actual demand for target horizons `+2h..+24h` (`01:00–23:00`). |
| `temperature_c_target_realized` (`T(D, h)`) | `BLOCKED_FUTURE_REALIZED` | Realized future temperature at target hour; not an operational NWP forecast available at $D-1$. |
| `humidity_pct_target_realized` (`RH(D, h)`) | `BLOCKED_FUTURE_REALIZED` | Realized future humidity at target hour; not available at $D-1$ issue time. |
