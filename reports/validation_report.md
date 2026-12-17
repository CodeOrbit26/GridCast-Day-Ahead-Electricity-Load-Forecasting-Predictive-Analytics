# Time-Series Cross-Validation Report — Phase 05

**Cross-Validator:** `DayAheadExpandingCV` ([src/utils/splitting.py](../src/utils/splitting.py))
**Training/CV Pool:** `2023-01-31 00:00:00+05:30` to `2024-12-31 23:00:00+05:30` (`701` complete days, `16,824` hourly rows after `720h` lag warmup; `16,787` observed hours)
**Final Holdout Test Set:** `2025-01-01 00:00:00+05:30` to `2025-12-31 23:00:00+05:30` (**completely untouched** during Phase 05 CV)

---

## 1. Why Custom Chronological Splitting Replaced `TimeSeriesSplit`

Standard `sklearn.model_selection.TimeSeriesSplit` splits purely by raw sample count (`n // (k + 1)`), which violates operational day-ahead forecasting in three ways:
1. **Mid-Day Boundary Splits:** Arbitrary sample counts can terminate training mid-day (e.g., `14:00`) and start validation at `15:00`, breaking the 24-hour (`00:00–23:00`) calendar-day forecast structure.
2. **Missing Issue-Cutoff Gap Awareness:** Under an earlier market cutoff (e.g., `issue_hour = 12` on $D-1$), training up to `23:00` on $D-1$ leaks post-cutoff observations (`13:00–23:00`) into Fold Day 1.
3. **Preprocessing Leakage Risk:** Pre-scaling features before `TimeSeriesSplit` leaks future fold mean/variance.

`DayAheadExpandingCV` enforces:
- **Exact 24h Calendar Boundaries:** Every validation block starts at `00:00` and ends at `23:00` (`N_val % 24 == 0`), aligned to `6` contiguous seasonal validation periods across `2024` (`366` leap-year days = `8,784` rows, `8,774` observed hours).
- **Strict Forecast Issue-Time Cutoff:** For validation starting on $D_{\text{start}}$, training ends at or before $t_{\text{issue}, 1} = (D_{\text{start}} - 1\text{ day}) + \text{issue\_hour}$. At `issue_hour=23`, `gap_hours = 0`; at `issue_hour=12`, `DayAheadExpandingCV` automatically enforces an `11h` gap (`D-1 13:00–23:00` excluded from training).
- **Rolling Day-Ahead Verification & Per-Fold Scaling:** Inside every fold, `_verify_rolling_day_ahead_origins` checks complete 24h day blocks, and `TrainOnlyFeatureScaler` is fitted **exclusively on observed training rows of that fold**.

---

## 2. Expanding Fold Geometry Metadata (`issue_hour = D-1 23:00`)

| Fold | Validation Period | Train Start | Train End | First Issue TS | Validation Start | Validation End | Train Rows (Obs) | Val Rows (Obs) | Val Days | Horizon |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|
| **1** | Jan–Feb 2024 (Winter) | `2023-01-31 00:00` | `2023-12-31 23:00` | `2023-12-31 23:00` | `2024-01-01 00:00` | `2024-02-29 23:00` | `8,040` (`8,013`) | `1,440` (`1,440`) | `60` | `24h` |
| **2** | Mar–Apr 2024 (Spring/Summer) | `2023-01-31 00:00` | `2024-02-29 23:00` | `2024-02-29 23:00` | `2024-03-01 00:00` | `2024-04-30 23:00` | `9,480` (`9,453`) | `1,464` (`1,462`) | `61` | `24h` |
| **3** | May–Jun 2024 (Heat/Pre-Monsoon) | `2023-01-31 00:00` | `2024-04-30 23:00` | `2024-04-30 23:00` | `2024-05-01 00:00` | `2024-06-30 23:00` | `10,944` (`10,915`) | `1,464` (`1,461`) | `61` | `24h` |
| **4** | Jul–Aug 2024 (Core Monsoon) | `2023-01-31 00:00` | `2024-06-30 23:00` | `2024-06-30 23:00` | `2024-07-01 00:00` | `2024-08-31 23:00` | `12,408` (`12,376`) | `1,488` (`1,488`) | `62` | `24h` |
| **5** | Sep–Oct 2024 (Post-Monsoon) | `2023-01-31 00:00` | `2024-08-31 23:00` | `2024-08-31 23:00` | `2024-09-01 00:00` | `2024-10-31 23:00` | `13,896` (`13,864`) | `1,464` (`1,464`) | `61` | `24h` |
| **6** | Nov–Dec 2024 (Winter Peak) | `2023-01-31 00:00` | `2024-10-31 23:00` | `2024-10-31 23:00` | `2024-11-01 00:00` | `2024-12-31 23:00` | `15,360` (`15,328`) | `1,464` (`1,459`) | `61` | `24h` |

![Expanding Folds Timeline](figures/16_cv_expanding_folds.png)

---

## 3. Validation Performance Across Seasonal Periods

### 3.1 Pooled Out-of-Fold Summary (`2024`, `8,774` Observed Validation Hours)

| Model | Pooled MAE (MW) | Pooled RMSE (MW) | Pooled MAPE (%) | Pooled WAPE (%) | Pooled sMAPE (%) | Pooled MBE (MW) | Fold MAE Mean ± SD (MW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ridge_raw_mw`** (`alpha=10`) | **`14.840`** | **`19.979`** | **`3.535`** | **`3.622`** | **`3.600`** | `-7.163` | `14.892 ± 8.558` |
| `ridge_ratio` (`alpha=10`) | `15.404` | `21.119` | `3.653` | `3.760` | `3.728` | `-7.545` | `15.464 ± 9.715` |
| `seasonal_naive_daytype` | `15.527` | `20.740` | `3.884` | `3.790` | `3.877` | `-0.193` | `15.524 ± 0.916` |
| `prev_day_same_hour` | `16.672` | `21.671` | `4.116` | `4.069` | `4.116` | **`-0.119`** | `16.677 ± 1.469` |
| `prev_week_same_hour` | `19.057` | `24.485` | `4.792` | `4.652` | `4.792` | `-0.410` | `19.041 ± 2.127` |

### 3.2 Per-Fold Breakdown (MAE in MW / WAPE in %)

| Fold (Period) | `seasonal_naive_daytype` | `prev_day_same_hour` | `prev_week_same_hour` | `ridge_raw_mw` | `ridge_ratio` |
|---|---:|---:|---:|---:|---:|
| **F1:** Jan–Feb 2024 (Winter) | **`14.359` (`3.10%`)** | `17.172` (`3.71%`) | `17.197` (`3.71%`) | `32.331` (`6.98%`) | `35.269` (`7.61%`) |
| **F2:** Mar–Apr 2024 (Spring/Summer) | `16.226` (`4.27%`) | `16.020` (`4.22%`) | `19.529` (`5.14%`) | **`11.111` (`2.93%`)** | `11.171` (`2.94%`) |
| **F3:** May–Jun 2024 (Heat/Pre-Monsoon) | `15.071` (`3.95%`) | `15.576` (`4.08%`) | `16.745` (`4.39%`) | **`11.184` (`2.93%`)** | `11.254` (`2.95%`) |
| **F4:** Jul–Aug 2024 (Core Monsoon) | `15.686` (`4.42%`) | `15.418` (`4.35%`) | `22.744` (`6.41%`) | `11.949` (`3.37%`) | **`11.577` (`3.26%`)** |
| **F5:** Sep–Oct 2024 (Post-Monsoon) | `14.944` (`3.80%`) | `16.500` (`4.19%`) | `19.024` (`4.83%`) | **`10.745` (`2.73%`)** | `11.090` (`2.82%`) |
| **F6:** Nov–Dec 2024 (Winter Peak) | `16.858` (`3.47%`) | `19.377` (`3.98%`) | `19.006` (`3.91%`) | **`12.030` (`2.47%`)** | `12.424` (`2.55%`) |

![CV Period Comparison](figures/17_cv_period_comparison.png)

---

## 4. Analytical Interpretation Across Validation Periods

1. **Critical Fold 1 Annual-Cycle Discovery:** In **Fold 1 (`Jan–Feb 2024`)**, both `ridge_raw_mw` (`32.33 MW`, `MBE = -31.87 MW`) and `ridge_ratio` (`35.27 MW`, `MBE = -34.77 MW`) degrade sharply, whereas in **Folds 2–6** they crush every baseline (`10.75–12.42 MW` MAE, `2.47–3.37%` WAPE). Root-cause attribution shows why:
   - After dropping `2023-01-01..2023-01-30` for the 30-day lag warmup, Fold 1's training window (`2023-01-31..2023-12-31`) contains **zero January observations** (`11` months instead of a full `12`-month cycle).
   - Meanwhile, linear regression assigns positive slope to raw sawtooth `month` (`1..12`), so stepping from `month=12` (December) to `month=1` (January) subtracts `~13 MW` spuriously (`-42.23 MW` January bias vs. `-20.80 MW` in February).
   - This proves why multi-fold seasonal evaluation is mandatory and explains why Fold 2+ (covering a full 12-month cycle) and non-linear tree models (next phase) avoid linear sawtooth extrapolation traps.
2. **Season-Dependent Baseline Difficulty:** Among baselines, `prev_week_same_hour` spikes sharply to **`22.74 MW` MAE (`6.41%` WAPE)** during **Fold 4 (`Jul–Aug` Core Monsoon)** due to multi-day monsoon cloud/rain transitions and the `15 Aug` holiday, and `prev_day_same_hour` degrades in **Fold 6 (`Nov–Dec` Winter Peak)** (`19.38 MW` MAE) during steep winter demand ramp-ups.
3. **Feature-Based Gain Once Full Annual Cycle Is Observed (Folds 2–6):** Across Folds 2–6, feature-based linear models reduce MAE from `15.07–16.86 MW` (`seasonal_naive_daytype`) down to **`10.75–12.03 MW`** (`~28–30%` error reduction), confirming strong predictive signal in our Phase 04 leakage-free feature pipeline prior to introducing Gradient Boosting in Phase 06.

---

## 5. Saved Structured Artifacts
- `data/processed/phase05_cv_predictions_2024.parquet`
- `reports/experiments/phase05_cv_folds_metadata.csv`
- `reports/experiments/phase05_cv_fold_metrics.csv`
- `reports/experiments/phase05_cv_summary.json`
- `reports/figures/16_cv_expanding_folds.png`, `reports/figures/17_cv_period_comparison.png`
