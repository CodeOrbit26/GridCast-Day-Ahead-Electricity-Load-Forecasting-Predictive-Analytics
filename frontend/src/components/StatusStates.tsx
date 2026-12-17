import type { ReactNode } from "react";
import { AlertCircle, Database, Loader2 } from "lucide-react";

export function LoadingState({ label = "Loading verified telemetry..." }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 rounded-lg border border-slate-200 bg-white px-6 py-12 text-sm text-slate-600">
      <Loader2 className="h-4 w-4 animate-spin text-sky-700" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorAlert({
  title = "Request Failed",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
        <div>
          <p className="font-medium">{title}</p>
          <p className="mt-0.5 text-red-800">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="shrink-0 rounded border border-red-300 bg-white px-2.5 py-1 text-xs font-medium text-red-800 hover:bg-red-100"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-slate-200 bg-white px-6 py-12 text-center">
      <Database className="h-6 w-6 text-slate-400" />
      <h3 className="mt-3 text-sm font-semibold text-slate-900">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-slate-600">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function KpiStat({
  label,
  value,
  sublabel,
  accent = false,
}: {
  label: string;
  value: string;
  sublabel?: string;
  accent?: boolean;
}) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-4 py-3.5">
      <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">{label}</p>
      <p
        className={`mt-1.5 text-xl font-semibold tracking-tight tabular-nums ${
          accent ? "text-amber-700" : "text-slate-900"
        }`}
      >
        {value}
      </p>
      {sublabel && <p className="mt-1 truncate text-xs text-slate-600">{sublabel}</p>}
    </div>
  );
}
