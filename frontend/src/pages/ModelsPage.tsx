import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../api/client";
import { ErrorAlert, LoadingState } from "../components/StatusStates";
import type { MetricsResponse, ModelsResponse } from "../types/api";

type FilterMode = "all" | "persisted" | "baselines";

export function ModelsPage() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [registry, setRegistry] = useState<ModelsResponse | null>(null);
  const [filter, setFilter] = useState<FilterMode>("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [mRes, modRes] = await Promise.all([apiClient.getMetrics(), apiClient.getModels()]);
      setMetrics(mRes);
      setRegistry(modRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model comparison telemetry.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const filteredLeaderboard = useMemo(() => {
    if (!metrics) return [];
    if (filter === "persisted") return metrics.leaderboard.filter((r) => r.is_inferable);
    if (filter === "baselines") return metrics.leaderboard.filter((r) => !r.is_inferable);
    return metrics.leaderboard;
  }, [metrics, filter]);

  const chartData = useMemo(() => {
    if (!metrics) return [];
    return metrics.leaderboard
      .filter((r) => r.model_id !== "naive_persistence")
      .map((r) => ({
        name: r.model_id,
        display: r.display_name,
        mae_mw: r.mae_mw,
        rmse_mw: r.rmse_mw,
        isTop: r.rank === 1,
        isBaseline: r.category === "baseline",
      }));
  }, [metrics]);

  if (loading) return <LoadingState label="Loading verified model benchmarks and artifact metadata..." />;
  if (error) return <ErrorAlert message={error} onRetry={() => void loadData()} />;
  if (!metrics || !registry) return null;

  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
          Verified Model Benchmarking
        </p>
        <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
          Model Comparison & Artifact Registry
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Out-of-sample evaluation across {metrics.evaluation_window_2025} paired with recorded fit timings and{" "}
          {metrics.evaluation_window_2024_cv}.
        </p>
      </div>

      {/* Registry Summary Strip */}
      <div className="rounded-lg border border-slate-200 bg-white px-5 py-4 text-xs text-slate-700">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="font-semibold text-slate-900">Saved Model Inventory ({registry.total_artifacts_count} artifacts, {registry.total_storage_mb.toFixed(2)} MB):</span>{" "}
            {registry.inferable_count} trained forecasting models loadable for live inference +{" "}
            <span className="font-mono">phase04_train_scaler.joblib</span> (used for scaled Ridge linear evaluation; not a standalone forecaster).
          </div>
          <span className="rounded bg-slate-100 px-2.5 py-1 font-mono text-[11px] text-slate-700">
            Approved Default: {registry.default_model_id}
          </span>
        </div>
      </div>

      {/* MAE Chart */}
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              2025 Holdout MAE (MW) Across Evaluated Models & Baselines
            </h3>
            <p className="text-xs text-slate-500">
              Excluding naive_persistence (73.010 MW) so differences across forecasting architectures remain legible.
            </p>
          </div>
        </div>
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 16, bottom: 52, left: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis
                dataKey="name"
                tick={{ fontSize: 10, fill: "#475569" }}
                interval={0}
                angle={-25}
                textAnchor="end"
                height={62}
              />
              <YAxis tick={{ fontSize: 11, fill: "#475569" }} unit=" MW" width={64} />
              <Tooltip
                contentStyle={{ backgroundColor: "#FFFFFF", borderColor: "#CBD5E1", fontSize: "12px" }}
                formatter={(v: number) => [`${v.toFixed(3)} MW`, "2025 Holdout MAE"]}
              />
              <Bar dataKey="mae_mw" radius={[3, 3, 0, 0]} isAnimationActive={false}>
                {chartData.map((entry) => (
                  <Cell
                    key={entry.name}
                    fill={entry.isTop ? "#0369A1" : entry.isBaseline ? "#94A3B8" : "#334155"}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Full Leaderboard Table */}
      <section className="rounded-lg border border-slate-200 bg-white">
        <div className="flex flex-col gap-3 border-b border-slate-200 px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Complete Evaluation Leaderboard</h3>
            <p className="text-xs text-slate-500">Ranked strictly by untouched 2025 Holdout MAE (MW)</p>
          </div>
          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs">
            {(
              [
                ["all", `All Models (${metrics.leaderboard.length})`],
                ["persisted", `Persisted ML (${registry.inferable_count})`],
                ["baselines", "Linear & Baselines (7)"],
              ] as const
            ).map(([key, lbl]) => (
              <button
                key={key}
                type="button"
                onClick={() => setFilter(key)}
                className={`rounded px-2.5 py-1 font-medium transition-colors ${
                  filter === key ? "bg-white text-slate-900 shadow-xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-4 py-2.5">Rank</th>
                <th className="px-4 py-2.5">Model</th>
                <th className="px-4 py-2.5">Mode</th>
                <th className="px-4 py-2.5 text-right">2025 MAE</th>
                <th className="px-4 py-2.5 text-right">2025 RMSE</th>
                <th className="px-4 py-2.5 text-right">WAPE (%)</th>
                <th className="px-4 py-2.5 text-right">MBE (MW)</th>
                <th className="px-4 py-2.5 text-right">R²</th>
                <th className="px-4 py-2.5 text-right">2024 CV MAE</th>
                <th className="px-4 py-2.5 text-right">CV Fit (s)</th>
                <th className="px-4 py-2.5 text-right">Full Fit (s)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {filteredLeaderboard.map((row) => (
                <tr key={row.model_id} className={row.rank === 1 ? "bg-sky-50/50 font-medium" : "hover:bg-slate-50"}>
                  <td className="px-4 py-2.5 font-mono text-slate-600">#{row.rank}</td>
                  <td className="px-4 py-2.5">
                    <div className="flex items-center gap-2">
                      <span className="text-slate-900">{row.display_name}</span>
                      {row.is_inferable && (
                        <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 border border-emerald-200">
                          Saved Artifact
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-600">{row.target_mode ?? "heuristic"}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-900">{row.mae_mw.toFixed(3)}</td>
                  <td className="px-4 py-2.5 text-right font-mono">{row.rmse_mw.toFixed(3)}</td>
                  <td className="px-4 py-2.5 text-right font-mono">{row.wape_pct.toFixed(3)}%</td>
                  <td className="px-4 py-2.5 text-right font-mono">{row.mbe_mw.toFixed(3)}</td>
                  <td className="px-4 py-2.5 text-right font-mono">{row.r2.toFixed(4)}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                    {row.cv_2024_mae_mw !== null ? row.cv_2024_mae_mw.toFixed(3) : <span className="text-slate-400">N/A</span>}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                    {row.cv_total_fit_seconds !== null ? `${row.cv_total_fit_seconds.toFixed(1)}s` : <span className="text-slate-400">N/A</span>}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                    {row.full_train_fit_seconds !== null ? `${row.full_train_fit_seconds.toFixed(2)}s` : <span className="text-slate-400">N/A</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Persisted Artifact Storage & CV Generalization Table */}
      <section className="rounded-lg border border-slate-200 bg-white">
        <div className="border-b border-slate-200 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-900">
            Persisted Backend Artifacts (9 `.joblib` Files · {registry.total_storage_mb.toFixed(2)} MB Total)
          </h3>
          <p className="text-xs text-slate-500">
            Lazy-cached on backend server (max {registry.max_cached_models} resident models) to minimize RAM footprint
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-4 py-2.5">Artifact ID</th>
                <th className="px-4 py-2.5">Role</th>
                <th className="px-4 py-2.5">Strategy</th>
                <th className="px-4 py-2.5 text-right">Size</th>
                <th className="px-4 py-2.5 text-center">Runtime Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {registry.models.map((m) => (
                <tr key={m.artifact_id} className="hover:bg-slate-50">
                  <td className="px-4 py-2 font-mono text-slate-900">{m.artifact_id}</td>
                  <td className="px-4 py-2 text-slate-600">
                    {m.artifact_role === "forecasting_model" ? "Forecasting Model" : "Preprocessor Scaler"}
                  </td>
                  <td className="px-4 py-2 font-mono text-slate-600">{m.strategy}</td>
                  <td className="px-4 py-2 text-right font-mono">{m.size_kb.toFixed(1)} KB</td>
                  <td className="px-4 py-2 text-center">
                    {!m.is_inferable ? (
                      <span className="text-slate-500">Pipeline helper</span>
                    ) : m.is_loaded ? (
                      <span className="rounded bg-sky-100 px-2 py-0.5 text-[10px] font-medium text-sky-800">
                        Resident in Cache
                      </span>
                    ) : (
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                        Lazy-Loaded
                      </span>
                    )}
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
