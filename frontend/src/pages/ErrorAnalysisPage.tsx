import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../api/client";
import { ErrorAlert, KpiStat, LoadingState } from "../components/StatusStates";
import type { ErrorAnalysisResponse } from "../types/api";

export function ErrorAnalysisPage() {
  const [dataset, setDataset] = useState<"cv2024" | "test2025">("cv2024");
  const [data, setData] = useState<ErrorAnalysisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [searchDay, setSearchDay] = useState("");

  const loadAnalysis = useCallback(async (ds: "cv2024" | "test2025") => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.getErrorAnalysis(ds);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load diagnostic error analysis.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAnalysis(dataset);
  }, [dataset, loadAnalysis]);

  const attribution40 = useMemo(() => {
    if (!data) return [];
    return data.extreme_error_attribution_2024.filter((b) => b.threshold_mw === 40);
  }, [data]);

  const filteredWorstDays = useMemo(() => {
    if (!data) return [];
    const q = searchDay.trim().toLowerCase();
    if (!q) return data.worst_days;
    return data.worst_days.filter(
      (d) =>
        d.date.toLowerCase().includes(q) ||
        d.season.toLowerCase().includes(q) ||
        d.failure_category.toLowerCase().includes(q) ||
        d.proven_evidence.toLowerCase().includes(q)
    );
  }, [data, searchDay]);

  if (loading && !data) return <LoadingState label="Loading diagnostic error slices..." />;
  if (error && !data) return <ErrorAlert message={error} onRetry={() => void loadAnalysis(dataset)} />;
  if (!data) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Diagnostic Failure Attribution
          </p>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
            Error Analysis: When Do We Fail, and Why?
          </h2>
          <p className="mt-1 text-sm text-slate-600">{data.scope_description}</p>
        </div>

        <div className="inline-flex rounded-md border border-slate-200 bg-white p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setDataset("cv2024")}
            className={`rounded px-3 py-1.5 font-medium ${
              dataset === "cv2024" ? "bg-slate-900 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            2024 Expanding CV (8,774 hrs)
          </button>
          <button
            type="button"
            onClick={() => setDataset("test2025")}
            className={`rounded px-3 py-1.5 font-medium ${
              dataset === "test2025" ? "bg-slate-900 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            2025 Holdout (8,745 hrs)
          </button>
        </div>
      </div>

      {error && <ErrorAlert message={error} onRetry={() => void loadAnalysis(dataset)} />}

      {/* Overall Slice KPIs */}
      <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-4">
        <KpiStat label="Overall MAE" value={`${data.overall_metrics.mae_mw.toFixed(3)} MW`} />
        <KpiStat label="Overall RMSE" value={`${data.overall_metrics.rmse_mw.toFixed(3)} MW`} />
        <KpiStat label="Overall WAPE" value={`${data.overall_metrics.wape_pct.toFixed(3)}%`} />
        <KpiStat label="Mean Bias (MBE)" value={`${data.overall_metrics.mbe_mw.toFixed(3)} MW`} />
      </div>

      {/* Hour & Horizon Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Error by Hour of Day (00:00–23:00 IST)</h3>
          <p className="mb-3 text-xs text-slate-500">
            Evening ramp & peak hours (18:00–22:00) carry higher volatility vs overnight trough
          </p>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.by_hour} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#475569" }} interval={2} />
                <YAxis tick={{ fontSize: 11, fill: "#475569" }} unit=" MW" width={58} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#FFFFFF", borderColor: "#CBD5E1", fontSize: "12px" }}
                  formatter={(v) => [`${Number(v).toFixed(2)} MW`]}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="mae_mw" name="Tuned GBR MAE" fill="#0369A1" radius={[2, 2, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="baseline_mae_mw" name="Seasonal Naive MAE" fill="#CBD5E1" radius={[2, 2, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-lg border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Error by Forecast Horizon (h+1 .. h+24)</h3>
          <p className="mb-3 text-xs text-slate-500">
            Error reflects diurnal load variance peaking at h+19..h+22 (evening residential surge)
          </p>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.by_horizon} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 10, fill: "#475569" }} interval={2} />
                <YAxis tick={{ fontSize: 11, fill: "#475569" }} unit=" MW" width={58} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#FFFFFF", borderColor: "#CBD5E1", fontSize: "12px" }}
                  formatter={(v) => [`${Number(v).toFixed(2)} MW`]}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="mae_mw" name="Tuned GBR MAE" stroke="#0369A1" strokeWidth={2.2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="rmse_mw" name="Tuned GBR RMSE" stroke="#D97706" strokeWidth={1.8} strokeDasharray="4 3" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Weekday & Month Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Error by Weekday</h3>
          <p className="mb-3 text-xs text-slate-500">MAE (MW) across Monday–Sunday</p>
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.by_weekday} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis tick={{ fontSize: 11, fill: "#475569" }} unit=" MW" width={58} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#FFFFFF", borderColor: "#CBD5E1", fontSize: "12px" }}
                  formatter={(v) => [`${Number(v).toFixed(2)} MW`]}
                />
                <Bar dataKey="mae_mw" name="MAE (MW)" fill="#334155" radius={[2, 2, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="baseline_mae_mw" name="Baseline MAE" fill="#CBD5E1" radius={[2, 2, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-lg border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Error by Calendar Month</h3>
          <p className="mb-3 text-xs text-slate-500">Monsoon transition months (Jun–Jul) show peak weather variance</p>
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.by_month} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis tick={{ fontSize: 11, fill: "#475569" }} unit=" MW" width={58} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#FFFFFF", borderColor: "#CBD5E1", fontSize: "12px" }}
                  formatter={(v) => [`${Number(v).toFixed(2)} MW`]}
                />
                <Line type="monotone" dataKey="mae_mw" name="MAE (MW)" stroke="#0369A1" strokeWidth={2.2} isAnimationActive={false} />
                <Line type="monotone" dataKey="baseline_mae_mw" name="Baseline MAE" stroke="#94A3B8" strokeWidth={1.6} strokeDasharray="4 4" isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Peak Demand Regimes & Extreme Attribution */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-slate-200 bg-white">
          <div className="border-b border-slate-200 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">Peak & Low Demand Regime Breakdown</h3>
            <p className="text-xs text-slate-500">Stratified error across empirical demand quantiles</p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Regime</th>
                  <th className="px-4 py-2.5 text-right">Hours</th>
                  <th className="px-4 py-2.5 text-right">MAE</th>
                  <th className="px-4 py-2.5 text-right">WAPE</th>
                  <th className="px-4 py-2.5 text-right">MBE</th>
                  <th className="px-4 py-2.5 text-right">MaxErr</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {data.by_demand_regime.map((r) => (
                  <tr key={r.label} className="hover:bg-slate-50">
                    <td className="px-4 py-2 font-medium text-slate-900">{r.label}</td>
                    <td className="px-4 py-2 text-right font-mono">{r.n_hours}</td>
                    <td className="px-4 py-2 text-right font-mono">{r.mae_mw.toFixed(2)}</td>
                    <td className="px-4 py-2 text-right font-mono">{r.wape_pct.toFixed(2)}%</td>
                    <td className="px-4 py-2 text-right font-mono">{r.mbe_mw.toFixed(2)}</td>
                    <td className="px-4 py-2 text-right font-mono text-red-700">
                      {r.max_abs_err_mw !== null ? r.max_abs_err_mw.toFixed(1) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {data.peak_exceedance_2025 && (
            <div className="border-t border-slate-200 bg-slate-50 px-5 py-3 text-xs text-slate-700 tabular-nums">
              <strong>2025 Above-Training-Max Extrapolation (&gt;{data.peak_exceedance_2025.train_peak_mw} MW up to {data.peak_exceedance_2025.test_max_mw} MW, {data.peak_exceedance_2025.n_hours} hrs):</strong>{" "}
              Tuned Ratio GBR MAE <span className="font-mono font-semibold text-sky-800">{data.peak_exceedance_2025.tuned_gbr_mae_mw} MW</span> vs. unnormalized Raw-MW HGBR MAE <span className="font-mono font-semibold text-red-700">{data.peak_exceedance_2025.raw_hgbr_mae_mw} MW</span>.
            </div>
          )}
        </section>

        <section className="rounded-lg border border-slate-200 bg-white">
          <div className="border-b border-slate-200 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">
              Extreme Error Root-Cause Attribution (2024 CV, |Err| &gt;= 40 MW, N=136)
            </h3>
            <p className="text-xs text-slate-500">{data.attribution_scope_note}</p>
          </div>
          <div className="divide-y divide-slate-100">
            {attribution40.map((b) => (
              <div key={b.driver_bucket} className="flex items-center justify-between px-5 py-2.5 text-xs">
                <div>
                  <p className="font-medium text-slate-900">{b.driver_bucket}</p>
                  <p className="text-[11px] text-slate-500 tabular-nums">{b.count_hours} severe hours</p>
                </div>
                <div className="flex items-center gap-3 tabular-nums">
                  <div className="h-2 w-24 overflow-hidden rounded-full bg-slate-100">
                    <div
                      className="h-full bg-sky-700"
                      style={{ width: `${Math.min(100, b.share_pct)}%` }}
                    />
                  </div>
                  <span className="w-12 text-right font-mono font-semibold text-slate-900">
                    {b.share_pct.toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Worst Forecast Days Case Studies */}
      <section className="rounded-lg border border-slate-200 bg-white">
        <div className="flex flex-col gap-2.5 border-b border-slate-200 px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">{data.worst_days_title}</h3>
            <p className="text-xs text-slate-500">Audited daily failures computed strictly from saved evaluation tables</p>
          </div>
          <input
            type="search"
            value={searchDay}
            onChange={(e) => setSearchDay(e.target.value)}
            placeholder="Filter date, season, or driver..."
            className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-xs text-slate-900 sm:w-64 focus:border-sky-700 focus:outline-none"
          />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-4 py-2.5">Date</th>
                <th className="px-4 py-2.5">Context</th>
                <th className="px-4 py-2.5 text-right">Daily MAE</th>
                <th className="px-4 py-2.5 text-right">Max Err</th>
                <th className="px-4 py-2.5 text-right">ΔTemp</th>
                <th className="px-4 py-2.5">Failure Category & Proven Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {filteredWorstDays.map((d) => (
                <tr key={d.date} className="hover:bg-slate-50">
                  <td className="px-4 py-2.5 font-mono font-medium text-slate-900 whitespace-nowrap">{d.date}</td>
                  <td className="px-4 py-2.5 text-slate-600 whitespace-nowrap">
                    {d.weekday} · {d.season}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono font-semibold text-red-700">
                    {d.mae_mw.toFixed(2)} MW
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono">{d.max_abs_err_mw.toFixed(1)} MW</td>
                  <td className="px-4 py-2.5 text-right font-mono">
                    {d.daily_temp_delta_c !== null ? (
                      d.daily_temp_delta_c >= 0
                        ? `+${d.daily_temp_delta_c.toFixed(2)}°C`
                        : `${d.daily_temp_delta_c.toFixed(2)}°C`
                    ) : (
                      <span className="text-slate-400">N/A</span>
                    )}
                  </td>
                  <td className="px-4 py-2.5">
                    <p className="font-medium text-slate-900">{d.failure_category}</p>
                    <p className="mt-0.5 text-[11px] text-slate-600">{d.proven_evidence}</p>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
