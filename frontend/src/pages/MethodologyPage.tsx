export function MethodologyPage() {
  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
          Architecture & Governance
        </p>
        <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
          Methodology, Causality & Limitations
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          How the forecasting platform isolates future telemetry, extrapolates annual peak growth, and handles verified failure regimes.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 text-sm text-slate-700">
          <h3 className="text-sm font-semibold text-slate-900">1. Zero-Leakage Causal Protocol</h3>
          <p>
            Every forecast for calendar day <span className="font-mono text-xs">D</span> (hours{" "}
            <span className="font-mono text-xs">00:00–23:00 Asia/Kolkata</span>) is restricted to observations at or before origin timestamp{" "}
            <span className="font-mono text-xs">issue_ts = (D - 1, issue_hour)</span>.
          </p>
          <ul className="list-disc pl-5 space-y-1.5 text-xs text-slate-600">
            <li><strong>Blocked Future Data:</strong> Realized Day-D load and Day-D weather (<span className="font-mono">temperature_c</span>, <span className="font-mono">humidity_pct</span>) are hard-excluded because no NWP archive exists.</li>
            <li><strong>63 Engineered Features:</strong> Deterministic calendar & cyclical encodings (23), causal lag & rolling demand statistics (20), pre-issue weather & cooling/heating degree-hours (15), and relative shape ratios (5).</li>
            <li><strong>Chronological Splits:</strong> 2023–2024 serves exclusively as the expanding-CV training pool; full year 2025 (8,745 observed hours across 365 days) remained untouched until final evaluation.</li>
          </ul>
        </section>

        <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 text-sm text-slate-700">
          <h3 className="text-sm font-semibold text-slate-900">2. Non-Stationary Peak Extrapolation</h3>
          <p>
            Mean demand grows ~4.9% per year (<span className="font-mono text-xs">390.69 -&gt; 409.65 -&gt; 429.74 MW</span>), with 2025 peaks reaching{" "}
            <span className="font-mono text-xs">675.0 MW</span> above the 2024 training ceiling (<span className="font-mono text-xs">631.6 MW</span>).
          </p>
          <ul className="list-disc pl-5 space-y-1.5 text-xs text-slate-600">
            <li>Predicting raw MW directly with gradient boosted trees fails above 631.6 MW (<span className="font-mono">49.74 MW</span> MAE, monotonic ceiling clipping).</li>
            <li>Predicting causal ratio <span className="font-mono">r_t = y_t / load_issue_roll24_mean_mw</span> lets tree leaves generalize multiplicative diurnal shapes cleanly (<span className="font-mono">26.08 MW</span> MAE above 631.6 MW; <span className="font-mono">11.874 MW</span> full-year 2025 MAE).</li>
          </ul>
        </section>

        <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 text-sm text-slate-700">
          <h3 className="text-sm font-semibold text-slate-900">3. Documented Failure Conditions</h3>
          <ul className="list-disc pl-5 space-y-1.5 text-xs text-slate-600">
            <li><strong>Weather Shocks Without NWP (58.09% of errors &gt;= 40 MW):</strong> Sudden storms or heatwaves shifting Day-D temperature by &gt;= 1.5°C relative to D-1 cannot be foreseen from lagged telemetry alone.</li>
            <li><strong>Point Forecasts Only:</strong> Deterministic conditional mean predictions lack prediction intervals (quantile bounds recommended before automated reserve scheduling).</li>
            <li><strong>Holiday Rebound Bias:</strong> Day-after-holiday transitions retain systematic underprediction bias (-13.51 MW MBE in 2025) as commercial/industrial load snaps back.</li>
          </ul>
        </section>

        <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-3 text-sm text-slate-700">
          <h3 className="text-sm font-semibold text-slate-900">4. Production REST API Surface</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="py-1.5 pr-3">Method & Route</th>
                  <th className="py-1.5">Purpose</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                <tr><td className="py-1.5 pr-3 text-sky-800">GET /api/health</td><td className="font-sans text-slate-600">Service health & dataset bounds</td></tr>
                <tr><td className="py-1.5 pr-3 text-sky-800">GET /api/models</td><td className="font-sans text-slate-600">Persisted model & scaler inventory</td></tr>
                <tr><td className="py-1.5 pr-3 text-sky-800">GET /api/metrics</td><td className="font-sans text-slate-600">Verified CV & 2025 Holdout benchmarks</td></tr>
                <tr><td className="py-1.5 pr-3 text-sky-800">POST /api/forecast</td><td className="font-sans text-slate-600">Leakage-safe 24-hour forecast generation</td></tr>
                <tr><td className="py-1.5 pr-3 text-sky-800">GET /api/forecast/history</td><td className="font-sans text-slate-600">Saved operational forecasts</td></tr>
                <tr><td className="py-1.5 pr-3 text-sky-800">GET /api/analysis/errors</td><td className="font-sans text-slate-600">Hour, horizon, weekday, month & peak errors</td></tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
