import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { HourlyPrediction } from "../types/api";

export function DemandChart({
  predictions,
  peakHour,
  height = 320,
}: {
  predictions: HourlyPrediction[];
  peakHour: number;
  height?: number;
}) {
  const chartData = predictions.map((p) => ({
    ...p,
    hourLabel: `${String(p.hour).padStart(2, "0")}:00`,
  }));

  const peakPoint = chartData.find((d) => d.hour === peakHour);

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={chartData} margin={{ top: 12, right: 16, bottom: 4, left: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
          <XAxis
            dataKey="hourLabel"
            tick={{ fontSize: 11, fill: "#475569" }}
            tickLine={false}
            axisLine={{ stroke: "#CBD5E1" }}
            interval={2}
          />
          <YAxis
            tick={{ fontSize: 11, fill: "#475569" }}
            tickLine={false}
            axisLine={false}
            domain={["auto", "auto"]}
            unit=" MW"
            width={68}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "#FFFFFF",
              borderColor: "#CBD5E1",
              borderRadius: "6px",
              fontSize: "12px",
              boxShadow: "0 2px 8px rgba(15, 23, 42, 0.08)",
            }}
            formatter={(val: number, name: string) => [
              `${val.toFixed(2)} MW`,
              name === "predicted_demand_mw" ? "Predicted Demand" : "D-1 Causal 24h Mean",
            ]}
            labelFormatter={(lbl, items) => {
              const payload = items?.[0]?.payload as { forecast_horizon_h?: number; is_holiday?: number } | undefined;
              const hol = payload?.is_holiday === 1 ? " · Holiday" : "";
              return `${lbl} (h+${payload?.forecast_horizon_h ?? "?"}${hol})`;
            }}
          />
          <Area
            type="monotone"
            dataKey="predicted_demand_mw"
            fill="#E0F2FE"
            fillOpacity={0.55}
            stroke="#0369A1"
            strokeWidth={2.25}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="causal_level_mw"
            stroke="#64748B"
            strokeWidth={1.5}
            strokeDasharray="5 4"
            dot={false}
            isAnimationActive={false}
          />
          {peakPoint && (
            <ReferenceDot
              x={peakPoint.hourLabel}
              y={peakPoint.predicted_demand_mw}
              r={5}
              fill="#D97706"
              stroke="#FFFFFF"
              strokeWidth={1.5}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
