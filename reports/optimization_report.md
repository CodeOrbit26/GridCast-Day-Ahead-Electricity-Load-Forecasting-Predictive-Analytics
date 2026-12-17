# Hyperparameter Optimization Report — Phase 07

**Validation Framework:** `DayAheadExpandingCV` across `6` seasonal 2024 folds (`8,774` observed validation hours; `2025` holdout test set kept **100% untouched**)
**Optimization Objective:** Minimize Pooled 2024 Out-of-Fold MAE (MW) reconstructed via causal level (`pred_ratio * load_issue_roll24_mean_mw`)
**Search Method:** Deterministic Randomized Search (`sklearn.model_selection.ParameterSampler`, `random_state=42`) evaluating `27` configurations (`162` chronological CV model fits; total compute `1,124.17s`)

---

## 1. Optimization Strategy & Search Space Design

### Why Deterministic Randomized Search Over Direct MW MAE?
1. **Avoiding Grid Explosion:** Exhaustively searching the 8-dimensional `HistGradientBoostingRegressor` grid exceeds `10,000` combinations (`> 60,000` fits). Randomized search explores diverse combinations of learning rate, iteration count, tree leaf/depth complexity, regularization, and feature subsampling under a fixed reproducible budget.
2. **True MW Objective Reconstruction:** Rather than optimizing `neg_mean_absolute_error` on raw unitless ratios inside `RandomizedSearchCV`, each fold reconstructs $\hat{y}_{\text{MW}} = \hat{r} \times L_{\text{causal}}$ and evaluates exact MW MAE on genuinely observed hours (`is_observed == True`), properly weighting high-demand peak hours against off-peak hours.
3. **Disabling Random Internal Early Stopping (`early_stopping=False`):** In `scikit-learn`, `HistGradientBoostingRegressor(early_stopping="auto")` activates an internal randomly shuffled 10% holdout once `n_samples > 10,000` (Folds 3–6). Setting `early_stopping=False` guarantees deterministic use of 100% of each chronological fold.

### Search Spaces Evaluated
- **`HistGradientBoostingRegressor` (`20` randomized trials + `1` untuned Phase 06 reference):**
  - `loss`: `["squared_error", "absolute_error"]`
  - `learning_rate`: `[0.02, 0.03, 0.05, 0.08, 0.12]`
  - `max_iter`: `[150, 250, 400, 600, 800]`
  - `max_depth`: `[None, 4, 6, 8, 10]`
  - `max_leaf_nodes`: `[15, 23, 31, 47, 63]`
  - `min_samples_leaf`: `[10, 20, 35, 50, 80]`
  - `l2_regularization`: `[0.0, 0.05, 0.1, 0.5, 1.0, 5.0]`
  - `max_features`: `[0.6, 0.75, 0.9, 1.0]`
- **`GradientBoostingRegressor` (`5` randomized trials + `1` untuned Phase 06 reference):**
  - Specifically evaluates stochastic row subsampling (`subsample` in `[0.7, 0.85, 1.0]`) and feature subsampling (`max_features` in `[0.5, 0.75, 1.0]`) alongside `n_estimators` `[120, 200, 300]`, `learning_rate` `[0.03, 0.05, 0.08]`, `max_depth` `[3, 4, 5]`, `min_samples_leaf` `[15, 25, 40]`.

---

## 2. Best Configuration Selected Strictly on 2024 CV

- **Winning Trial:** **`Trial #24` (`GradientBoostingRegressor`, Ratio Target)**
- **Saved Artifact:** `models/phase07_best_tuned_model.joblib` (fitted on `2023-01-31`–`2024-12-31` observed training rows in `17.246s`)
- **Hyperparameters:**
  - `n_estimators = 300`
  - `learning_rate = 0.05`
  - `max_depth = 5`
  - `min_samples_leaf = 15`
  - `subsample = 0.7`
  - `max_features = 0.5`
  - `loss = "squared_error"`
  - `random_state = 42`

---

## 3. Before-and-After Tuning Comparison (2024 CV Out-of-Fold)

| Model | Tuned? | 6-Fold CV Time (s) | MAE (MW) | RMSE (MW) | MAPE (%) | WAPE (%) | sMAPE (%) | MBE (MW) | $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Tuned Exact GBR (Trial #24)`** | Yes | `103.01` | **`11.554`** | **`15.086`** | **`2.820`** | **`2.820`** | **`2.832`** | `-2.314` | **`0.9704`** |
| `Untuned HistGBR (Phase 06, Trial #00)` | No | **`11.22`** | `11.608` | `15.167` | `2.831` | `2.833` | `2.841` | `-2.309` | `0.9701` |
| `Untuned Exact GBR (Phase 06, Trial #21)` | No | `144.10` | `11.774` | `15.346` | `2.884` | `2.874` | `2.892` | **`-1.892`** | `0.9693` |
| `Baseline: seasonal_naive_daytype` | No | `0.00` | `15.527` | `20.740` | `3.884` | `3.790` | `3.877` | `-0.193` | `0.9440` |

### Fold-by-Fold Comparison (`Untuned HistGBR` vs. `Tuned Exact GBR Trial #24`)

| Fold (2024 Period) | Untuned HistGBR MAE (MW) | Tuned GBR MAE (MW) | MAE Change (MW) | Untuned WAPE (%) | Tuned WAPE (%) |
|---|---:|---:|---:|---:|---:|
| **F1:** Jan–Feb (Winter) | `11.857` | **`11.486`** | **`-0.371`** | `2.558%` | **`2.478%`** |
| **F2:** Mar–Apr (Spring/Summer) | `11.301` | **`11.180`** | **`-0.121`** | `2.976%` | **`2.944%`** |
| **F3:** May–Jun (Heat/Pre-Monsoon) | **`10.959`** | `11.467` | `+0.508` | **`2.871%`** | `3.004%` |
| **F4:** Jul–Aug (Core Monsoon) | `11.905` | **`11.691`** | **`-0.214`** | `3.356%` | **`3.296%`** |
| **F5:** Sep–Oct (Post-Monsoon) | **`10.692`** | `10.734` | `+0.042` | **`2.715%`** | `2.726%` |
| **F6:** Nov–Dec (Winter Peak) | `12.936` | **`12.764`** | **`-0.172`** | `2.659%` | **`2.624%`** |

![HPO Trajectory](figures/21_hpo_search_trajectory.png)
![Before vs After Tuning](figures/22_hpo_before_after_and_hyperparams.png)

---

## 4. Key Insights & Compute Trade-Offs

1. **Why Stochastic Row & Feature Subsampling (`Trial #24`) Won:** Phase 04 identified `77` strongly collinear feature pairs (`|r| >= 0.90`). Introducing `subsample=0.70` and `max_features=0.50` in `GradientBoostingRegressor` decorrelates split selection across collinear lag/rolling features while `max_depth=5` captures deeper hour × temperature × holiday interactions—cutting exact GBR MAE by **`-0.220 MW` (`+1.87%`)** AND reducing its CV compute time from `144.1s` to `103.0s`.
2. **Modest Gain Over Phase 06 HistGBR (`+0.47%` / `-0.054 MW`):** Across `20` randomized `HistGradientBoostingRegressor` trials (`11.619–13.267 MW`), none beat the well-regularized Phase 06 baseline (`11.608 MW`), confirming that clean feature engineering and ratio-target framing already captured the bulk of achievable accuracy.
3. **Speed vs. Accuracy Trade-Off:** `Tuned Exact GBR (Trial #24)` achieves the lowest CV MAE (`11.554 MW`, `25.59%` improvement over `seasonal_naive_daytype`) and improves `4` of `6` seasonal folds, while `Untuned HistGBR (Trial #00)` sits within `0.054 MW` (`11.608 MW`) at **`9.2×` lower CV compute cost** (`11.22s` vs. `103.01s`). Both remain prime candidates for final evaluation & ensemble analysis once Phase 08+ unlocks holdout evaluation.

---

## 5. Saved Artifacts
- Model Artifact: `models/phase07_best_tuned_model.joblib`
- Search Config & Logs: `reports/experiments/phase07_best_config.json`, `phase07_hpo_trials.csv`, `phase07_before_after_comparison.csv`, `phase07_fold_before_after.csv`, `phase07_summary.json`
- Tuned OOF Predictions: `data/processed/phase07_tuned_cv_predictions_2024.parquet`
- Figures: `reports/figures/21_hpo_search_trajectory.png`, `22_hpo_before_after_and_hyperparams.png`
