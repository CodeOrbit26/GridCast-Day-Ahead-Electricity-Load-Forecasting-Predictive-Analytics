import type {
  ErrorAnalysisResponse,
  ForecastHistoryListResponse,
  ForecastRequest,
  ForecastResponse,
  HealthResponse,
  MetricsResponse,
  ModelsResponse,
} from "../types/api";

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";
const API_BASE = RAW_BASE.replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!res.ok) {
    let message = `HTTP ${res.status} error calling ${path}`;
    try {
      const payload = (await res.json()) as { detail?: unknown };
      if (typeof payload.detail === "string") {
        message = payload.detail;
      } else if (Array.isArray(payload.detail) && payload.detail.length > 0) {
        const first = payload.detail[0] as { msg?: string; loc?: string[] };
        message = `${first.loc?.join(".") ?? "input"}: ${first.msg ?? "invalid"}`;
      }
    } catch {
      // ignore non-JSON errors
    }
    throw new ApiError(res.status, message);
  }

  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getModels: () => requestJson<ModelsResponse>("/api/models"),
  getMetrics: () => requestJson<MetricsResponse>("/api/metrics"),
  generateForecast: (body: ForecastRequest) =>
    requestJson<ForecastResponse>("/api/forecast", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getForecastHistory: () => requestJson<ForecastHistoryListResponse>("/api/forecast/history"),
  getForecastDetail: (forecastId: string) =>
    requestJson<ForecastResponse>(`/api/forecast/history/${encodeURIComponent(forecastId)}`),
  getErrorAnalysis: (dataset: "cv2024" | "test2025") =>
    requestJson<ErrorAnalysisResponse>(`/api/analysis/errors?dataset=${dataset}`),
};

export function downloadForecastCsv(forecast: ForecastResponse): void {
  const headers = [
    "timestamp",
    "forecast_date",
    "hour",
    "forecast_horizon_h",
    "issue_timestamp",
    "predicted_demand_mw",
    "causal_level_mw",
    "is_holiday",
    "model_version",
    "generated_at_utc",
  ];
  const rows = forecast.predictions.map((p) =>
    [
      p.timestamp,
      p.forecast_date,
      p.hour,
      p.forecast_horizon_h,
      forecast.issue_timestamp,
      p.predicted_demand_mw.toFixed(3),
      p.causal_level_mw.toFixed(3),
      p.is_holiday,
      forecast.model_version,
      forecast.generated_at_utc,
    ].join(",")
  );
  const csv = [headers.join(","), ...rows].join("\n") + "\n";
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const link = document.createElement("a");
  const url = URL.createObjectURL(blob);
  link.setAttribute("href", url);
  link.setAttribute("download", `${forecast.forecast_id}.csv`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
