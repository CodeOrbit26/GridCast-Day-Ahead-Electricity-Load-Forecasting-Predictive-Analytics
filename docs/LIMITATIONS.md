# Known Limitations & Operational Risks

While `tuned_gbr_trial24` achieves `11.874 MW` MAE (`2.763%` WAPE, `R^2 = 0.9726`) on unseen `2025` test data, **strong test accuracy alone does not qualify this system for unsupervised grid dispatch deployment.** Seven documented constraints govern real-world risk:

1. **Absence of Day-Ahead NWP Weather Forecasts (Primary Error Driver):**
   - Strict zero-leakage restricts weather features to `D-1` telemetry. Unpredicted temperature shifts (`|T_D - T_{D-1}| >= 1.5°C`) explain **`58.09%` (`79 / 136`)** of severe CV errors `>= 40 MW` (`17.18 MW` MAE / `-12.63 MW` MBE under `> +2.5°C` warming shocks vs `10.94 MW` when `|ΔT| <= 1.0°C`).
   - Day-$D$ NWP forecasts (`temp`, `humidity`, cloud cover, precipitation) are essential before live utility integration.

2. **Excessive Autoregressive Shape Reliance (`+67.64 MW` Joint Group Sensitivity):**
   - `92.45%` of split impurity weight resides in 4 historical demand shape ratios scaled multiplicatively by `load_issue_roll24_mean_mw`. All 15 `D-1` weather variables yield `< 0.7%` impurity weight (`+0.660 MW` joint permutation importance).

3. **Holiday Abstraction & Day-After-Holiday Rebound Under-Forecasting:**
   - Binary `is_holiday` fails to resolve festival intensity differentials (`2024` Holi `+22.08 MW` / Dussehra `+21.64 MW` MBE; `3.893%` WAPE).
   - Because `load_issue_roll24_mean_mw` remains depressed on `D-1` holidays, **Day-After-Holiday** systematically under-forecasts across both years (`2024`: `14.06 MW` MAE, `-6.07 MW` MBE; `2025`: `16.32 MW` MAE, `-13.51 MW` MBE, peaking at `80.64 MW` single-hour error on `2025-08-16`).

4. **Negative Bias on Extreme Peaks & Growth Trend Shrinkage:**
   - Steady `~4.9%/yr` grid growth plus squared-error tree leaf averaging produces systematic under-forecasting (`MBE = -3.018 MW` overall `2025`, escalating to **`-14.696 MW` at `>= P95` Extreme Peaks** and `-23.985 MW` beyond `631.6 MW`).
   - Notice `ridge_raw_mw` (`11.891 MW` MAE, `15.108 MW` RMSE, `+2.643 MW` MBE) extrapolated linear growth slightly better in variance on full `2023–2024` training data, suggesting future hybrid tree+linear ensembling or periodic retraining.

5. **Irreducible Non-Weather Demand Regime Variance:**
   - `52 / 136` CV misses `>= 40 MW` (`38.2%`) occurred on non-holidays with `< 1.5°C` daily temperature change, pointing to unmeasured feeder switching, agricultural pump rostering, or industrial scheduling (`lag-1h` intra-day residual autocorrelation `0.8131`).

6. **Forecast Issue-Time Dependency (`issue_hour = 23` vs. `12`):**
   - `Trial #24` is calibrated for end-of-day origin (`23:00`). Day-ahead power market bidding typically closes midday (`12:00`), increasing minimum horizon lag by `+11h` and degrading baseline accuracy unless retrained for `issue_hour=12`.

7. **Upstream Telemetry Gaps & Deterministic Point Outputs:**
   - Missing `D-1` telemetry blocks (`prev_day_imputed == True`) propagate error into next-day lags (`16.98 MW` MAE in `2024` CV; `2024-11-20` `26.56 MW`). Trailing 24h blackouts are rejected by the Phase 10 production validator, and dispatch reserves additionally require quantile (`P10/P50/P90`) prediction intervals rather than point forecasts alone.

*(Full forensic diagnostics: [reports/error_analysis.md](../reports/error_analysis.md), [reports/failure_case_studies.md](../reports/failure_case_studies.md), [reports/model_limitations.md](../reports/model_limitations.md).)*
