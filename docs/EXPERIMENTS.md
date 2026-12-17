# Experiments Log — Modeling, Multi-Horizon & HPO Progression

All experiments strictly held out **`2025-01-01`–`2025-12-31`** until configuration freezing in Phase 07.

---

## 1. Phase 05–06: Model Architecture & Strategy Benchmark (`2024` Expanding CV, `8,774` Obs Hours)

| Experiment ID | Family | Strategy | Target Mode | 6-Fold CV Time (s) | Full `23–24` Fit (s) | MAE (MW) | RMSE (MW) | WAPE (%) | MBE (MW) | $R^2$ | Gain vs. Ref |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hgbr_global_ratio_l2` | HistGBR | Global Pooled | Ratio | `9.07` | `1.74` | **`11.608`** | **`15.167`** | **`2.833%`** | `-2.309` | **`0.9701`** | `+25.24%` |
| `gbr_exact_global_ratio` | Exact GBR | Global Pooled | Ratio | `142.48` | `35.01` | `11.774` | `15.346` | `2.874%` | `-1.892` | `0.9693` | `+24.17%` |
| `hgbr_global_ratio_l1` | HistGBR | Global Pooled | Ratio (`L1`) | `12.83` | `2.24` | `11.854` | `15.396` | `2.894%` | `-2.121` | `0.9691` | `+23.66%` |
| `hgbr_global_raw_mw` | HistGBR | Global Pooled | Raw MW | `8.98` | `1.81` | `11.855` | `15.450` | `2.894%` | `-3.359` | `0.9689` | `+23.65%` |
| `rf_global_ratio_ref` | Random Forest | Global Pooled | Ratio | `15.23` | `3.93` | `12.054` | `15.766` | `2.942%` | **`-0.800`** | `0.9676` | `+22.37%` |
| `hgbr_direct_multioutput_24d_ratio` | HistGBR × 24 | Direct 24D | Ratio | `105.40` | `21.29` | `12.472` | `16.410` | `3.044%` | `-2.715` | `0.9649` | `+19.68%` |
| `hgbr_per_horizon_24_ratio` | HistGBR × 24 | Per-Horizon | Ratio | `79.76` | `15.90` | `12.553` | `16.567` | `3.064%` | `-3.374` | `0.9643` | `+19.15%` |
| `ridge_raw_mw` | Ridge (`alpha=10`) | Linear | Raw MW | — | — | `14.840` | `19.979` | `3.622%` | `-7.163` | `0.9480` | `+4.42%` |
| `ridge_ratio` | Ridge (`alpha=10`) | Linear | Ratio | — | — | `15.404` | `21.119` | `3.760%` | `-7.545` | `0.9419` | `+0.79%` |
| `seasonal_naive_daytype` | Reference Baseline | Latest Day-Type | Raw MW | — | — | `15.527` | `20.740` | `3.790%` | `-0.193` | `0.9440` | `0.00%` |

**Experimental Insights:**
1. Global pooled cross-horizon sharing (`8,000–15,300` rows per fold) beat specialized 24-model splits (`11.608` vs `12.472 / 12.553 MW`) because `1/24` sample shrinkage hurts rare holiday and weather extremes.
2. Causal ratio normalization reduced negative growth bias (`-2.309 MW` vs `-3.359 MW` raw MW) and improved CV MAE by `0.247 MW` (and later prevented `-49.74 MW` peak clipping on `2025`).
3. Ridge CV pooled MAE (`14.840 MW`) suffered from **Fold 1 (`Jan–Feb 2024`: `32.33 MW`)** because dropping `2023-01` for lag warmup left linear regression fitting raw month `1..12` monotonically without prior January anchors; in Folds 2–6 Ridge scored `10.75–12.42 MW`.

---

## 2. Phase 07: Deterministic Randomized HPO (`27` Configs × `6` Folds = `162` Fits, `1,124.17s`)

- **Search Space:**
  - `HistGradientBoostingRegressor` (`20` trials + untuned Trial `0`): `loss` (`squared_error`, `absolute_error`), `learning_rate` `[0.02..0.12]`, `max_iter` `[150..800]`, `max_depth` `[None, 4, 6, 8, 10]`, `max_leaf_nodes` `[15..63]`, `min_samples_leaf` `[10..80]`, `l2_regularization` `[0.0..5.0]`, `max_features` `[0.6..1.0]`, `early_stopping=False`.
  - `GradientBoostingRegressor` (`5` trials + untuned Trial `21`): `n_estimators` `[120, 200, 300]`, `learning_rate` `[0.03, 0.05, 0.08]`, `max_depth` `[3, 4, 5]`, `min_samples_leaf` `[15, 25, 40]`, `subsample` `[0.7, 0.85, 1.0]`, `max_features` `[0.5, 0.75, 1.0]`.

| Rank | Trial # | Model | Key Tuned Settings | 6-Fold CV Time (s) | Pooled MAE (MW) | Pooled RMSE (MW) | WAPE (%) | MBE (MW) |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| **1** | **24** | **`GradientBoostingRegressor`** | `n_est=300, lr=0.05, depth=5, leaf=15, sub=0.7, max_feat=0.5` | `103.01` | **`11.554`** | **`15.086`** | **`2.820%`** | `-2.314` |
| 2 | 0 | `HistGBR` (Untuned Ref) | `max_iter=300, lr=0.05, leaves=31, leaf=20, l2=0.1` | **`11.22`** | `11.608` | `15.167` | `2.833%` | `-2.309` |
| 3 | 8 | `HistGradientBoostingRegressor` | `max_iter=600, lr=0.05, depth=10, leaves=31, leaf=35, l2=5.0, mf=0.9` | `18.80` | `11.619` | `15.171` | `2.836%` | `-2.709` |
| 5 | 23 | `GradientBoostingRegressor` | `n_est=300, lr=0.03, depth=5, leaf=15, sub=1.0, max_feat=0.75` | `235.64` | `11.696` | `15.252` | `2.855%` | **`-1.910`** |
| 13 | 21 | `Exact GBR` (Untuned Ref) | `n_est=200, lr=0.05, depth=4, leaf=20, sub=0.85, max_feat=1.0` | `144.10` | `11.774` | `15.346` | `2.874%` | `-1.892` |
| 28 | 7 | `HistGradientBoostingRegressor` | `loss=absolute_error, lr=0.02, max_iter=150` | `7.20` | `13.267` | `17.240` | `3.239%` | `-0.870` |

*(Full 27-trial table: [phase07_hpo_trials.csv](../reports/experiments/phase07_hpo_trials.csv).)*
