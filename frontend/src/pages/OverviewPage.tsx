import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Download, Play } from "lucide-react";
import { apiClient, downloadForecastCsv } from "../api/client";
import { DemandChart } from "../components/DemandChart";
import { EmptyState, ErrorAlert, KpiStat, LoadingState } from "../components/StatusStates";
import type { ForecastResponse, HealthResponse, LeaderboardEntry } from "../types/api";

function formatShortTime(iso: string): string {
  if (!iso) return "Unavailable";
  return iso.replace("T", " ").replace("+00:00", " UTC").replace("+05:30", " IST").slice(0, 23);
}

export function OverviewPage({ health }: { health: HealthResponse | null }) {
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [histRes, metricsRes] = await Promise.all([
        apiClient.getForecastHistory(),
        apiClient.getMetrics(),
      ]);
      setLeaderboard(metricsRes.leaderboard.slice(0, 5));

      if (histRes.items.length > 0) {
        const latest = await apiClient.getForecastDetail(histRes.items[0].forecast_id);
        setForecast(latest);
      } else {
        setForecast(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load operational overview.");
    } finally {
      setLoading(false);
    }
  }, []);

  const handleGenerateInitialForecast = useCallback(async () => {
    setGenerating(true);
    setError(null);
    try {
      const generated = await apiClient.generateForecast({
        forecast_date: "2026-01-01",
        model_id: health?.default_model_id ?? "tuned_gbr_trial24",
        issue_hour: 23,
        is_holiday: false,
      });
      setForecast(generated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate initial forecast.");
    } finally {
      setGenerating(false);
    }
  }, [health?.default_model_id]);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Operational Overview
          </p>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
            Day-Ahead Electricity Load Outlook
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Verified causal predictions issued at D-1 23:00 {health?.timezone ?? "Asia/Kolkata"} without future demand or weather leakage.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          {forecast && (
            <button
              type="button"
              onClick={() => downloadForecastCsv(forecast)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </button>
          )}
          <Link
            to="/forecast"
            className="inline-flex items-center gap-1.5 rounded-md bg-sky-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-sky-800"
          >
            New Forecast
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {error && <ErrorAlert message={error} onRetry={() => void loadOverview()} />}
      {loading && <LoadingState label="Loading latest forecast and benchmark telemetry..." />}

      {!loading && !error && !forecast && (
        <EmptyState
          title="No Saved Day-Ahead Forecasts Available"
          description="No operational forecast runs exist on disk yet. Run the approved model on 2026-01-01 or open the Forecast Studio to choose a target date and model."
          action={
            <div className="flex flex-wrap items-center justify-center gap-2.5">
              <button
                type="button"
                disabled={generating}
                onClick={() => void handleGenerateInitialForecast()}
                className="inline-flex items-center gap-1.5 rounded-md bg-sky-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-sky-800 disabled:opacity-60"
              >
                <Play className="h-3.5 w-3.5" />
                {generating ? "Generating..." : "Run Default Forecast (2026-01-01)"}
              </button>
              <Link
                to="/forecast"
                className="rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Open Forecast Studio
              </Link>
            </div>
          }
        />
      )}

      {!loading && forecast && (
        <>
          {/* 6 Required Dashboard KPIs */}
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-3">
            <KpiStat
              label="Total Predicted Demand"
              value={`${forecast.summary.total_energy_mwh.toLocaleString(undefined, { maximumFractionDigits: 2 })} MWh`}
              sublabel={`Target Date: ${forecast.forecast_date} (24 hourly intervals)`}
            />
            <KpiStat
              label="Average Predicted Demand"
              value={`${forecast.summary.mean_mw.toFixed(2)} MW`}
              sublabel={`Min: ${forecast.summary.min_mw.toFixed(1)} MW at ${String(forecast.summary.trough_hour).padStart(2, "0")}:00`}
            />
            <KpiStat
              label="Predicted Peak Demand"
              value={`${forecast.summary.max_mw.toFixed(2)} MW`}
              sublabel={`Causal 24h Reference: ${forecast.causal_level_mw.toFixed(1)} MW`}
              accent
            />
            <KpiStat
              label="Peak Demand Timestamp"
              value={formatShortTime(forecast.summary.peak_timestamp)}
              sublabel={`Forecast Horizon h+${forecast.summary.peak_hour + 1}`}
            />
            <KpiStat
              label="Selected Model"
              value={forecast.model_display_name}
              sublabel={`${forecast.algorithm_family} (${forecast.target_mode})`}
            />
            <KpiStat
              label="Last Forecast Generation Time"
              value={formatShortTime(forecast.generated_at_utc)}
              sublabel={`Origin Cutoff: ${formatShortTime(forecast.issue_timestamp)}`}
            />
          </div>

          {/* Primary 24h Curve */}
          <section className="rounded-lg border border-slate-200 bg-white p-5">
            <div className="mb-4 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  24-Hour Day-Ahead Load Curve ({forecast.forecast_date})
                </h3>
                <p className="text-xs text-slate-500">
                  Solid blue: predicted hourly load (MW) · Dashed slate: D-1 causal 24h mean ({forecast.causal_level_mw.toFixed(1)} MW) · Amber dot: peak hour
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500 tabular-nums">
                {forecast.predictions.length} intervals · {forecast.summary.status}
              </span>
            </div>
            <DemandChart predictions={forecast.predictions} peakHour={forecast.summary.peak_hour} height={320} />
          </section>
        </>
      )}

      {!loading && leaderboard.length > 0 && (
        <section className="rounded-lg border border-slate-200 bg-white">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Top Models on Untouched 2025 Holdout (8,745 Observed Hours)
              </h3>
              <p className="text-xs text-slate-500">Verified metrics from frozen Phase 09 evaluation artifacts</p>
            </div>
            <Link to="/models" className="text-xs font-medium text-sky-700 hover:underline">
              Full Comparison →
            </Link>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Rank</th>
                  <th className="px-4 py-2.5">Model</th>
                  <th className="px-4 py-2.5 text-right">2025 MAE (MW)</th>
                  <th className="px-4 py-2.5 text-right">RMSE (MW)</th>
                  <th className="px-4 py-2.5 text-right">WAPE (%)</th>
                  <th className="px-4 py-2.5 text-right">R²</th>
                  <th className="px-4 py-2.5 text-right">vs Baseline</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {leaderboard.map((row) => (
                  <tr key={row.model_id} className={row.rank === 1 ? "bg-sky-50/50 font-medium" : ""}>
                    <td className="px-4 py-2.5 font-mono text-slate-600">#{row.rank}</td>
                    <td className="px-4 py-2.5 text-slate-900">{row.display_name}</td>
                    <td className="px-4 py-2.5 text-right font-mono">{row.mae_mw.toFixed(3)}</td>
                    <td className="px-4 py-2.5 text-right font-mono">{row.rmse_mw.toFixed(3)}</td>
                    <td className="px-4 py-2.5 text-right font-mono">{row.wape_pct.toFixed(3)}%</td>
                    <td className="px-4 py-2.5 text-right font-mono">{row.r2.toFixed(4)}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-emerald-700">
                      {row.mae_gain_vs_baseline_pct !== null ? `+${row.mae_gain_vs_baseline_pct.toFixed(2)}%` : "N/A"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
