import { useCallback, useEffect, useMemo, useState } from "react";
import { Download, Loader2, Play, ShieldCheck } from "lucide-react";
import { apiClient, downloadForecastCsv } from "../api/client";
import { DemandChart } from "../components/DemandChart";
import { EmptyState, ErrorAlert, KpiStat, LoadingState } from "../components/StatusStates";
import type { ForecastResponse, ModelArtifactSummary } from "../types/api";

const PRESET_DATES = [
  { label: "Next Calendar Day (2026-01-01)", date: "2026-01-01" },
  { label: "2025 Holdout Summer Peak (2025-05-20)", date: "2025-05-20" },
  { label: "2025 Holdout Winter Day (2025-01-15)", date: "2025-01-15" },
];

export function ForecastPage() {
  const [models, setModels] = useState<ModelArtifactSummary[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [forecastDate, setForecastDate] = useState("2026-01-01");
  const [selectedModelId, setSelectedModelId] = useState("tuned_gbr_trial24");
  const [issueHour, setIssueHour] = useState(23);
  const [isHoliday, setIsHoliday] = useState(false);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);

  const inferableModels = useMemo(
    () => models.filter((m) => m.is_inferable && m.model_id !== null),
    [models]
  );

  const executeForecast = useCallback(
    async (dateStr: string, modelId: string, cutoffHour: number, holidayFlag: boolean) => {
      setRunning(true);
      setError(null);
      try {
        const res = await apiClient.generateForecast({
          forecast_date: dateStr,
          model_id: modelId,
          issue_hour: cutoffHour,
          is_holiday: holidayFlag,
        });
        setForecast(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Forecast generation failed.");
      } finally {
        setRunning(false);
      }
    },
    []
  );

  useEffect(() => {
    let active = true;
    async function init() {
      setModelsLoading(true);
      try {
        const [res, hist] = await Promise.all([
          apiClient.getModels(),
          apiClient.getForecastHistory(),
        ]);
        if (!active) return;
        setModels(res.models);
        setSelectedModelId(res.default_model_id);
        if (hist.items.length > 0) {
          const latest = await apiClient.getForecastDetail(hist.items[0].forecast_id);
          if (active) setForecast(latest);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Could not load registered models.");
        }
      } finally {
        if (active) setModelsLoading(false);
      }
    }
    void init();
    return () => {
      active = false;
    };
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void executeForecast(forecastDate, selectedModelId, issueHour, isHoliday);
  };

  if (modelsLoading && models.length === 0) {
    return <LoadingState label="Loading model registry and history bounds..." />;
  }

  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
          Interactive Forecasting Engine
        </p>
        <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
          Day-Ahead Forecast Generator
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Generate all 24 hourly predictions (00:00–23:00 IST) strictly from pre-issue observations up to{" "}
          <span className="font-mono text-xs text-slate-800">(D - 1, issue_hour)</span>. Historical dates between
          2023-02-01 and 2025-12-31 automatically mask future observations to prevent leakage.
        </p>
      </div>

      {/* Controls Form */}
      <form
        onSubmit={handleSubmit}
        className="rounded-lg border border-slate-200 bg-white p-5 space-y-4"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div>
            <label htmlFor="forecast-date" className="block text-xs font-medium text-slate-700">
              Forecast Target Date (YYYY-MM-DD)
            </label>
            <input
              id="forecast-date"
              type="date"
              min="2023-02-01"
              max="2026-01-01"
              value={forecastDate}
              onChange={(e) => setForecastDate(e.target.value)}
              required
              className="mt-1.5 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-700 focus:outline-none"
            />
          </div>

          <div className="lg:col-span-2">
            <label htmlFor="model-select" className="block text-xs font-medium text-slate-700">
              Trained Model Artifact ({inferableModels.length} persisted models)
            </label>
            <select
              id="model-select"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="mt-1.5 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-700 focus:outline-none"
            >
              {inferableModels.map((m) => (
                <option key={m.model_id ?? m.artifact_id} value={m.model_id ?? ""}>
                  {m.display_name} — {m.metrics_2025_test ? `2025 MAE ${m.metrics_2025_test.mae_mw.toFixed(3)} MW` : m.target_mode}
                  {m.is_default ? " (Approved Default)" : ""}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="issue-hour" className="block text-xs font-medium text-slate-700">
              D-1 Origin Cutoff Hour
            </label>
            <select
              id="issue-hour"
              value={issueHour}
              onChange={(e) => setIssueHour(Number(e.target.value))}
              className="mt-1.5 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-700 focus:outline-none"
            >
              <option value={23}>23:00 IST (Operational Default)</option>
              <option value={12}>12:00 IST (Market Sensitivity)</option>
            </select>
          </div>
        </div>

        <div className="flex flex-col gap-3 border-t border-slate-100 pt-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={isHoliday}
                onChange={(e) => setIsHoliday(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-sky-700 focus:ring-sky-700"
              />
              Mark Target Date as Public Holiday
            </label>

            <div className="flex flex-wrap items-center gap-1.5">
              {PRESET_DATES.map((preset) => (
                <button
                  key={preset.date}
                  type="button"
                  onClick={() => setForecastDate(preset.date)}
                  className="rounded border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-100"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {forecast && (
              <button
                type="button"
                onClick={() => downloadForecastCsv(forecast)}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" />
                Download CSV
              </button>
            )}
            <button
              type="submit"
              disabled={running}
              className="inline-flex items-center gap-1.5 rounded-md bg-sky-700 px-4 py-2 text-xs font-medium text-white hover:bg-sky-800 disabled:opacity-60"
            >
              {running ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Generating...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  Generate 24-Hour Forecast
                </>
              )}
            </button>
          </div>
        </div>
      </form>

      {error && <ErrorAlert title="Forecast Rejected or Failed" message={error} />}

      {!forecast && !running && (
        <EmptyState
          title="Ready to Generate Day-Ahead Forecast"
          description="Choose a target calendar date and trained model above, then click Generate 24-Hour Forecast to execute leakage-safe inference."
        />
      )}

      {forecast && (
        <>
          <div className="flex items-center gap-2 rounded-md border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-900">
            <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-700" />
            <span>
              <strong>Causality Verified:</strong> History truncated strictly at{" "}
              <span className="font-mono">{forecast.history_end}</span> ({forecast.history_rows_used.toLocaleString()} pre-issue rows; {forecast.imputed_hours_in_history} imputed gaps cleanly excluded from targets).
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-4">
            <KpiStat
              label="Total Energy"
              value={`${forecast.summary.total_energy_mwh.toLocaleString(undefined, { maximumFractionDigits: 2 })} MWh`}
              sublabel={`Date: ${forecast.forecast_date}`}
            />
            <KpiStat
              label="Average Load"
              value={`${forecast.summary.mean_mw.toFixed(2)} MW`}
              sublabel={`D-1 24h Mean: ${forecast.causal_level_mw.toFixed(2)} MW`}
            />
            <KpiStat
              label="Peak Demand"
              value={`${forecast.summary.max_mw.toFixed(2)} MW`}
              sublabel={`At ${String(forecast.summary.peak_hour).padStart(2, "0")}:00 IST (h+${forecast.summary.peak_hour + 1})`}
              accent
            />
            <KpiStat
              label="Minimum Trough"
              value={`${forecast.summary.min_mw.toFixed(2)} MW`}
              sublabel={`At ${String(forecast.summary.trough_hour).padStart(2, "0")}:00 IST`}
            />
          </div>

          <section className="rounded-lg border border-slate-200 bg-white p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Interactive 24-Hour Prediction Schedule — {forecast.model_display_name}
                </h3>
                <p className="text-xs text-slate-500">
                  Saved forecast ID: <span className="font-mono">{forecast.forecast_id}</span> · Generated {forecast.generated_at_utc}
                </p>
              </div>
              {!forecast.issue_hour_matches_training && (
                <span className="rounded bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-800">
                  Market cutoff (issue_hour={forecast.issue_hour})
                </span>
              )}
            </div>
            <DemandChart predictions={forecast.predictions} peakHour={forecast.summary.peak_hour} height={330} />
          </section>

          <section className="rounded-lg border border-slate-200 bg-white">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
              <h3 className="text-sm font-semibold text-slate-900">Hourly Demand Schedule (MW)</h3>
              <span className="text-xs text-slate-500 tabular-nums">24 hourly intervals</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-2.5">Hour</th>
                    <th className="px-4 py-2.5">Horizon</th>
                    <th className="px-4 py-2.5">Timestamp (IST)</th>
                    <th className="px-4 py-2.5 text-right">Predicted Demand (MW)</th>
                    <th className="px-4 py-2.5 text-right">vs D-1 24h Mean</th>
                    <th className="px-4 py-2.5 text-center">Holiday</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {forecast.predictions.map((p) => {
                    const isPeak = p.hour === forecast.summary.peak_hour;
                    const delta = p.predicted_demand_mw - p.causal_level_mw;
                    return (
                      <tr key={p.hour} className={isPeak ? "bg-amber-50/70 font-medium" : "hover:bg-slate-50"}>
                        <td className="px-4 py-2 font-mono">{String(p.hour).padStart(2, "0")}:00</td>
                        <td className="px-4 py-2 font-mono text-slate-500">h+{p.forecast_horizon_h}</td>
                        <td className="px-4 py-2 font-mono text-slate-600">{p.timestamp}</td>
                        <td className="px-4 py-2 text-right font-mono text-slate-900">
                          {p.predicted_demand_mw.toFixed(3)}
                          {isPeak && (
                            <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                              PEAK
                            </span>
                          )}
                        </td>
                        <td className={`px-4 py-2 text-right font-mono ${delta >= 0 ? "text-slate-700" : "text-sky-700"}`}>
                          {delta >= 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2)} MW
                        </td>
                        <td className="px-4 py-2 text-center text-slate-600">{p.is_holiday === 1 ? "Yes" : "No"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
