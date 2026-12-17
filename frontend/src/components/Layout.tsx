import { useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  BookOpen,
  CalendarClock,
  History,
  LayoutDashboard,
  Menu,
  X,
} from "lucide-react";
import type { HealthResponse } from "../types/api";

const NAV_ITEMS = [
  { to: "/", label: "Overview Dashboard", icon: LayoutDashboard },
  { to: "/forecast", label: "Day-Ahead Forecast", icon: CalendarClock },
  { to: "/models", label: "Model Comparison", icon: BarChart3 },
  { to: "/errors", label: "Error Analysis", icon: Activity },
  { to: "/history", label: "Historical Forecasts", icon: History },
  { to: "/methodology", label: "About & Methodology", icon: BookOpen },
];

export function Layout({
  health,
  children,
}: {
  health: HealthResponse | null;
  children: ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const navContent = (
    <nav className="flex flex-col gap-1 px-3 py-4">
      {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === "/"}
          onClick={() => setMobileOpen(false)}
          className={({ isActive }) =>
            `flex items-center gap-2.5 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
              isActive
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            }`
          }
        >
          <Icon className="h-4 w-4 shrink-0" />
          <span>{label}</span>
        </NavLink>
      ))}
    </nav>
  );

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 lg:flex-row">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex">
        <div className="border-b border-slate-200 px-5 py-4">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-sky-700">
            GridCast Analytics
          </p>
          <h1 className="mt-0.5 text-base font-semibold tracking-tight text-slate-900">
            Day-Ahead Load Forecaster
          </h1>
        </div>
        <div className="flex-1">{navContent}</div>
        <div className="border-t border-slate-200 px-5 py-3.5 text-xs text-slate-600">
          <div className="flex items-center gap-2">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                health?.status === "ok" ? "bg-emerald-600" : "bg-amber-500"
              }`}
            />
            <span className="font-medium text-slate-800">
              {health?.status === "ok" ? "API & Model Ready" : "Checking Backend..."}
            </span>
          </div>
          {health && (
            <div className="mt-1.5 space-y-0.5 text-[11px] text-slate-500 tabular-nums">
              <p>History: {health.dataset_rows.toLocaleString()} hrs ({health.timezone})</p>
              <p>Models: {health.inferable_models_count} inferable artifacts</p>
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Header */}
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 lg:hidden">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-wider text-sky-700">
            GridCast Analytics
          </p>
          <p className="text-sm font-semibold text-slate-900">Day-Ahead Load Forecaster</p>
        </div>
        <button
          type="button"
          onClick={() => setMobileOpen((prev) => !prev)}
          aria-label="Toggle navigation"
          className="rounded-md border border-slate-200 p-1.5 text-slate-700 hover:bg-slate-100"
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </header>
      {mobileOpen && (
        <div className="border-b border-slate-200 bg-white lg:hidden">{navContent}</div>
      )}

      {/* Main Content */}
      <main className="flex-1 overflow-x-hidden">
        <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:px-8">{children}</div>
      </main>
    </div>
  );
}
