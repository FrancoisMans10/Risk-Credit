import React, { useEffect, useState } from "react";
import { getExploration } from "../api/api";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
} from "recharts";
import { Loader2 } from "lucide-react";

const chartTheme = {
  bg: "transparent",
  grid: "#1e2a3a",
  text: "#94a3b8",
  tooltip: { backgroundColor: "#141c2b", border: "1px solid #1e2a3a", color: "#e2e8f0", fontSize: 13, fontFamily: "'JetBrains Mono', monospace" },
};
const tx = { fontSize: 12, fill: "#94a3b8", fontFamily: "'JetBrains Mono'" };

export default function DataExploration() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getExploration().then(setData).catch(() => {}).finally(() => setLoading(false));
  }, []);

  if (loading)
    return <div className="flex items-center justify-center h-64"><Loader2 className="animate-spin" size={24} style={{ color: "var(--amber)" }} /></div>;
  if (!data) return <p className="bb-mono text-[14px]" style={{ color: "var(--red)" }}>FAILED TO LOAD DATA</p>;

  const { summary, target_distribution, preview, descriptive_stats } = data;
  const targetChart = target_distribution.labels.map((l, i) => ({
    name: l, value: target_distribution.values[i], pct: target_distribution.percentages[i],
  }));

  return (
    <div className="space-y-4">
      {/* KPIs */}
      <div className="grid grid-cols-4 gap-3">
        {[
          { label: "CLIENTS", value: summary.n_clients.toLocaleString(), color: "var(--amber)" },
          { label: "VARIABLES", value: summary.n_variables, color: "var(--cyan)" },
          { label: "MISSING", value: summary.missing_values, color: summary.missing_values > 0 ? "var(--red)" : "var(--green)" },
          { label: "ACCEPT RATE", value: `${summary.acceptance_rate}%`, color: "var(--green)" },
        ].map((k) => (
          <div key={k.label} className="bb-card">
            <p className="bb-label">{k.label}</p>
            <p className="bb-mono text-2xl font-bold mt-1" style={{ color: k.color }}>{k.value}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Target */}
        <div className="bb-card">
          <div className="bb-title">TARGET DISTRIBUTION</div>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={targetChart}>
              <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} />
              <XAxis dataKey="name" tick={tx} />
              <YAxis tick={tx} />
              <Tooltip contentStyle={chartTheme.tooltip} formatter={(v, _, p) => [`${v.toLocaleString()} (${p.payload.pct}%)`, "Clients"]} />
              <Bar dataKey="value" radius={[3, 3, 0, 0]}>
                <Cell fill="#3b82f6" />
                <Cell fill="#f59e0b" />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Descriptive stats */}
        <div className="bb-card">
          <div className="bb-title">DESCRIPTIVE STATISTICS</div>
          <div className="overflow-auto max-h-[280px]">
            <table className="w-full bb-mono text-[13px]">
              <thead>
                <tr style={{ borderBottom: "1px solid var(--border)" }}>
                  {descriptive_stats.length > 0 && Object.keys(descriptive_stats[0]).map((k) => (
                    <th key={k} className="px-3 py-2 text-left font-medium" style={{ color: "var(--text-muted)" }}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {descriptive_stats.map((row, i) => (
                  <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                    {Object.values(row).map((v, j) => (
                      <td key={j} className="px-3 py-1.5" style={{ color: j === 0 ? "var(--cyan)" : "var(--text-secondary)" }}>
                        {typeof v === "number" ? v.toFixed(2) : v}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Preview */}
      <div className="bb-card">
        <div className="bb-title">DATA PREVIEW — TOP 20</div>
        <div className="overflow-auto max-h-[350px]">
          <table className="w-full bb-mono text-[13px]">
            <thead>
              <tr>
                {preview.length > 0 && Object.keys(preview[0]).map((k) => (
                  <th key={k} className="px-3 py-2 text-left font-medium whitespace-nowrap sticky top-0" style={{ color: "var(--amber)", background: "var(--bg-card)" }}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.map((row, i) => (
                <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                  {Object.values(row).map((v, j) => (
                    <td key={j} className="px-3 py-1.5 whitespace-nowrap" style={{ color: "var(--text-secondary)" }}>
                      {typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(2)) : v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
