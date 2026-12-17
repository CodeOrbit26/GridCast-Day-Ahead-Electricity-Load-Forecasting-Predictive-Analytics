# Data Dictionary — `day-ahead-load-forecaster`

All facts below were directly verified from the files in `data/` and the data-generation script `data/generate_datasets.py`.

---

## 1. Primary Forecasting Dataset: `data/raw/regional_demand_hourly.csv`

- **File Path:** `data/raw/regional_demand_hourly.csv`
- **File Size:** `946,099` bytes (~`924 KB`)
- **Row Count:** `26,304` hourly records
- **Time Range:** `2023-01-01 00:00:00` to `2025-12-31 23:00:00`
  - `2023`: `8,760` hours (`8,733` non-null `demand_mw`, `27` missing)
  - `2024` (leap year): `8,784` hours (`8,774` non-null `demand_mw`, `10` missing)
  - `2025`: `8,760` hours (`8,745` non-null `demand_mw`, `15` missing)
- **Sampling Frequency:** Strictly hourly (`1h`); `0` missing timestamps; `0` duplicate timestamps; strictly monotonically increasing.
- **Timestamp Format & Timezone:** ISO-like string `YYYY-MM-DD HH:MM:SS` (`tz=None` / timezone-naive in CSV). Per `data/generate_datasets.py`, timestamps represent local wall-clock time in `Asia/Kolkata` for Gwalior, Madhya Pradesh (`26.22°N, 78.18°E`), which has no Daylight Saving Time transitions.

### 1.1 Column Schema & Observed Summary Statistics

| Column | Raw / Parsed Dtype | Unit | Non-Null Count | Missing Count | Min | 25% | Median (50%) | Mean | 75% | Max | Std | Role |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `timestamp` | `str` -> `datetime64[ns]` | Local timestamp | `26,304` | `0` | `2023-01-01 00:00:00` | `2023-10-01 23:45:00` | `2024-07-01 23:30:00` | — | `2025-04-01 23:15:00` | `2025-12-31 23:00:00` | — | Time index |
| `demand_mw` | `float64` | MW | `26,252` | `52` | `169.4` | `362.3` | `418.5` | `410.09` | `471.6` | `675.0` | `89.54` | **Target variable** |
| `temperature_c` | `float64` | °C | `26,304` | `0` | `4.1` | `20.6` | `26.6` | `25.91` | `31.4` | `46.7` | `7.92` | Exogenous feature (weather) |
| `humidity_pct` | `int64` | % | `26,304` | `0` | `8` | `39` | `54` | `52.79` | `65` | `100` | `17.51` | Exogenous feature (weather) |
| `is_holiday` | `int64` | `{0, 1}` | `26,304` | `0` | `0` | `0` | `0` | `0.02` | `0` | `1` | `0.14` | Exogenous feature (calendar) |

### 1.2 Yearly Demand Growth Profile (`demand_mw`)

| Year | Non-Null Hours | Mean (MW) | Std (MW) | Min (MW) | Max (MW) | YoY Mean Growth |
|---|---:|---:|---:|---:|---:|---:|
| `2023` | `8,733` | `390.83` | `83.79` | `169.4` | `604.2` | — |
| `2024` | `8,774` | `409.67` | `87.65` | `188.6` | `631.6` | `+4.82%` |
| `2025` | `8,745` | `429.73` | `92.72` | `192.2` | `675.0` | `+4.90%` |

*Note:* Year-over-year level growth is a critical modeling constraint because `2025` peaks (`675.0 MW`) exceed the `2023–2024` training maximum (`631.6 MW`) by `43.4 MW`.

### 1.3 Verified Missing Value Blocks in `demand_mw` (`52` hours total)

All missing values occur as `12` contiguous multi-hour SCADA-gap blocks (durations `2–6` hours); no block crosses the `2024-12-31` / `2025-01-01` split boundary:

| Block # | Start Timestamp | End Timestamp | Duration (Hours) | Year |
|---:|---|---|---:|---:|
| 1 | `2023-05-18 03:00:00` | `2023-05-18 08:00:00` | 6 | 2023 |
| 2 | `2023-05-27 21:00:00` | `2023-05-28 01:00:00` | 5 | 2023 |
| 3 | `2023-08-01 03:00:00` | `2023-08-01 08:00:00` | 6 | 2023 |
| 4 | `2023-10-05 22:00:00` | `2023-10-06 02:00:00` | 5 | 2023 |
| 5 | `2023-11-06 17:00:00` | `2023-11-06 21:00:00` | 5 | 2023 |
| 6 | `2024-04-30 22:00:00` | `2024-05-01 02:00:00` | 5 | 2024 |
| 7 | `2024-11-19 15:00:00` | `2024-11-19 17:00:00` | 3 | 2024 |
| 8 | `2024-12-20 07:00:00` | `2024-12-20 08:00:00` | 2 | 2024 |
| 9 | `2025-04-11 00:00:00` | `2025-04-11 01:00:00` | 2 | 2025 |
| 10 | `2025-05-30 09:00:00` | `2025-05-30 14:00:00` | 6 | 2025 |
| 11 | `2025-06-17 07:00:00` | `2025-06-17 10:00:00` | 4 | 2025 |
| 12 | `2025-06-22 16:00:00` | `2025-06-22 18:00:00` | 3 | 2025 |

### 1.4 Verified Holiday Calendar (`is_holiday == 1`)

Every marked holiday has `is_holiday == 1` for all `24` hours of that calendar date (`23` days = `552` hours total):
- **2023 (`8` days):** `2023-01-26`, `2023-03-08`, `2023-04-22`, `2023-08-15`, `2023-10-02`, `2023-10-24`, `2023-11-12`, `2023-12-25`
- **2024 (`8` days):** `2024-01-26`, `2024-03-25`, `2024-04-11`, `2024-08-15`, `2024-10-02`, `2024-10-12`, `2024-10-31`, `2024-12-25`
- **2025 (`7` days):** `2025-01-26`, `2025-03-14`, `2025-03-31`, `2025-08-15`, `2025-10-02`, `2025-10-20`, `2025-12-25`

### 1.5 Synthetic Generation Mechanics (`data/generate_datasets.py`, `SEED = 2026`)

Documented solely for domain understanding and error-analysis interpretation (models must NOT hardcode generator formulas):
- **Base load:** Domestic + commercial diurnal curve (`shape[hour]`), scaled by `360 * 1.055^years`, weekday/weekend multiplier (`0.97` Saturday, `0.92` Sunday), and holiday multiplier (`0.88`).
- **Cooling load:** Non-linear above `26 °C` (`CDD = max(temp - 26, 0)`), amplified by humidity (`1 + 0.004 * (rh - 40)`), evening hours (`shape > 1.0`), and `1.06^years` growth.
- **Heating load:** Cold mornings (`05:00–09:00`) when `temperature_c < 14 °C` (`HDD = max(14 - temp, 0)`).
- **Agricultural pumping:** Rabi season (`Nov–Feb`, peaking `Dec–Jan`), concentrated in night/early-morning supply blocks (`22:00–06:00`), growing at `1.04^years`.
- **Stochastic component:** Multiplicative `exp(AR(1))` with persistence $\phi = 0.9$, $\sigma = 0.025$ — introducing irreducible day-ahead noise plus weather persistence (`AR(1)` day-level temperature anomalies with $\phi = 0.85$).

### 1.6 Phase 01 Cleaned Output Dataset: `data/processed/regional_demand_hourly_clean.parquet` (and `.csv`)

Generated reproducibly by `scripts/run_phase01_validation.py` without modifying `data/raw/regional_demand_hourly.csv` (verified via SHA-256 `062af381034955ff220fa01c459674ee17ac89d2004bd4f6902b104845d1ce13`).

- **Row Count & Continuity:** `26,304` rows, `0` records deleted, continuous `1h` frequency (`pd.infer_freq == 'h'`), monotonic increasing index.
- **Timezone:** `datetime64[ns, Asia/Kolkata]` (`UTC+05:30`), `0` offset transitions and `0` DST anomalies across `1,096` calendar days (`2023-01-01T00:00:00+05:30` to `2025-12-31T23:00:00+05:30`).
- **Imputation Policy:** Causal level-scaled `lag_24` (`y[t-24] * y[s-1] / y[s-25]`) fills the `52` missing `demand_mw` hours (`12` blocks) strictly from pre-gap past observations (zero leakage across midnight blocks or split boundaries).

| Column | Dtype | Missing | Description |
|---|---|---:|---|
| `timestamp` (index) | `datetime64[ns, Asia/Kolkata]` | `0` | Hourly interval start in local `Asia/Kolkata` time |
| `demand_mw` | `float64` | `0` | Causally cleaned regional hourly demand (MW); non-imputed values identical to raw (`min=169.4`, `median=418.4`, `mean=410.03`, `max=675.0`, `std=89.57`) |
| `demand_mw_raw` | `float64` | `52` | Original raw demand values preserved verbatim for auditability and unbiased metric evaluation |
| `is_demand_imputed` | `bool` | `0` | `True` for the `52` causally imputed hours (`27` in 2023, `10` in 2024, `15` in 2025) |
| `is_demand_outlier_iqr` | `bool` | `0` | Diagnostic flag (`109` rows outside IQR fences `[198.35, 635.55]` MW); preserved without deletion |
| `is_demand_outlier_hourly_z` | `bool` | `0` | Diagnostic flag (`6` rows with hour-of-day Modified Z-score `> 3.5`); preserved without deletion |
| `temperature_c` | `float64` | `0` | Observed temperature (°C) |
| `humidity_pct` | `int64` | `0` | Observed relative humidity (%) |
| `is_holiday` | `int64` | `0` | Binary holiday flag (`0/1`) |

---

## 2. Companion Datasets in `data/` (Out of Scope for Direct 2023–2025 Regional Training)

These files exist in `data/` for other course modules and are documented here for completeness and scope boundaries:

### 2.1 `data/solar_weather_hourly.csv`
- **Size & Rows:** `406,995` bytes; `8,760` rows; `0` missing values; `0` duplicates.
- **Range:** `2025-01-01 00:00:00` to `2025-12-31 23:00:00` (**2025 only** — does not cover 2023–2024 training years).
- **Columns:** `timestamp` (`str`->`datetime64[ns]`), `ghi_wm2` (`float64`, `0.0–1036.0`), `dni_wm2` (`float64`), `dhi_wm2` (`float64`), `temp_air_c` (`float64`), `wind_speed_ms` (`float64`, `0.2–6.4`), `humidity_pct` (`int64`, `8–96`).
- **Scope Note:** Excluded from 2023–2025 load model training due to missing 2023–2024 coverage. Could only be explored in optional 2025-only net-load or PV post-hoc analysis if explicitly isolated.

### 2.2 `data/smart_meter_30min.csv.gz`
- **Size & Rows:** `3,735,521` bytes compressed; `866,200` rows; `100` meters (`MTR001`–`MTR100`).
- **Range & Resolution:** `2025-01-01 00:00:00` to `2025-06-30 23:30:00` (`30min`, **Jan–Jun 2025 only**).
- **Columns:** `meter_id` (`object`), `timestamp` (`datetime64[ns]`), `kwh` (`float64`).
- **Known Quality Issues:** `14,311` NaN `kwh` values, `400` duplicate `(meter_id, timestamp)` rows, `146` negative `kwh` values, `80` extreme spikes (`> 500 kWh`), and `~3,000` dropped timestamps (synthetic faults/theft in 9 meters).
- **Scope Note:** Used for Days 2 & 7 consumer analytics; not aligned in scope or timespan with 2023–2025 regional day-ahead forecasting.

### 2.3 `data/consumer_master.csv`
- **Size & Rows:** `2,691` bytes; `100` rows; `0` missing values.
- **Columns:** `meter_id` (`MTR001`–`MTR100`), `category` (`Residential`, `Commercial`, `Small Industry`), `sanctioned_load_kw` (`float64`, `1.5–103.5 kW`), `feeder_id` (`F1`–`F4`).
- **Scope Note:** Metadata for `smart_meter_30min.csv.gz`; out of scope for regional load forecasting.
