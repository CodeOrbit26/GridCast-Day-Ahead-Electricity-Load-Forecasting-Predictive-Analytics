# External Data Notes

No external third-party files are required at runtime for this repository.

All meteorological and calendar covariates (`temperature_c`, `humidity_pct`, and
`is_holiday`) are bundled directly inside the canonical raw dataset:

- [`data/raw/regional_demand_hourly.csv`](../raw/regional_demand_hourly.csv)

Consistent with the project's **zero-leakage day-ahead forecasting discipline**,
realized future-day weather observations (`temperature_c`, `humidity_pct`) from
target day `D` are **never** injected as model inputs, because numerical weather
prediction (NWP) forecast archives issued at `D-1 23:00 IST` are not present in
the dataset. Only weather summaries observed at or prior to forecast issue time
(`D-1 23:00 IST`) and deterministic calendar / holiday indicators known ahead of
time are permitted as forecasting features.
