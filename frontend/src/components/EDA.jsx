import React, { useEffect, useState } from "react";
import { getEDA } from "../api/api";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, Cell,
} from "recharts";
import { Loader2 } from "lucide-react";

const tt = { backgroundColor: "#141c2b", border: "1px solid #1e2a3a", color: "#e2e8f0", fontSize: 13, fontFamily: "'JetBrains Mono', monospace" };
const grid = "#1e2a3a";
const tx = { fontSize: 12, fill: "#94a3b8", fontFamily: "'JetBrains Mono'" };

export default function EDA() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getEDA().then(setData).catch(() => {}).finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="flex items-center justify-center h-64"><Loader2 className="animate-spin" size={24} style={{ color: "var(--amber)" }} /></div>;
  if (!data) return <p className="bb-mono text-[14px]" style={{ color: "var(--red)" }}>FAILED TO LOAD</p>;

  const { correlations, correlation_matrix, boxplot_data, categorical_distributions } = data;

  const corrChart = correlations.map((c) => ({
    variable: c.variable,
    correlation: c.correlation,
    fill: c.correlation > 0 ? "#22c55e" : "#ef4444",
  }));

  return (
    <div className="space-y-4">
      {/* Correlations */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="bb-card">
          <div className="bb-title">TOP CORRELATIONS</div>
          <table className="w-full bb-mono text-[13px]">
            <thead>
              <tr style={{ borderBottom: "1px solid var(--border)" }}>
                <th className="py-1.5 text-left font-medium" style={{ color: "var(--text-muted)" }}>VAR</th>
                <th className="py-1.5 text-right font-medium" style={{ color: "var(--text-muted)" }}>CORR</th>
              </tr>
            </thead>
            <tbody>
              {correlations.slice(0, 8).map((c) => (
                <tr key={c.variable} style={{ borderBottom: "1px solid var(--border)" }}>
                  <td className="py-1.5" style={{ color: "var(--text-secondary)" }}>{c.variable}</td>
                  <td className="py-1.5 text-right" style={{ color: c.correlation > 0 ? "var(--green)" : "var(--red)" }}>
                    {c.correlation > 0 ? "+" : ""}{c.correlation.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="lg:col-span-2 bb-card">
          <div className="bb-title">CORRELATION BAR — PERSONAL LOAN</div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={corrChart} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke={grid} />
              <XAxis type="number" tick={tx} />
              <YAxis dataKey="variable" type="category" width={130} tick={tx} />
              <Tooltip contentStyle={tt} formatter={(v) => v.toFixed(4)} />
              <Bar dataKey="correlation" radius={[0, 3, 3, 0]}>
                {corrChart.map((e, i) => <Cell key={i} fill={e.fill} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Boxplot summaries */}
      <div className="bb-card">
        <div className="bb-title">NUMERIC DISTRIBUTIONS BY CLASS</div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {["Income", "CCAvg", "Age"].map((col) => {
            const d0 = boxplot_data[`${col}_0`];
            const d1 = boxplot_data[`${col}_1`];
            return (
              <div key={col} className="p-3 rounded-sm" style={{ background: "var(--bg-tertiary)", border: "1px solid var(--border)" }}>
                <p className="bb-mono text-[14px] font-semibold mb-3" style={{ color: "var(--text-primary)" }}>{col}</p>
                <div className="grid grid-cols-2 gap-4 bb-mono text-[12px]">
                  {[{ label: "REJECTED", d: d0, color: "var(--blue)" }, { label: "ACCEPTED", d: d1, color: "var(--amber)" }].map((g) => (
                    <div key={g.label}>
                      <p className="font-semibold mb-1.5" style={{ color: g.color }}>{g.label}</p>
                      {["min", "q1", "median", "q3", "max", "mean"].map((s) => (
                        <div key={s} className="flex justify-between py-0.5" style={{ color: "var(--text-muted)" }}>
                          <span>{s}</span>
                          <span style={{ color: "var(--text-secondary)" }}>{g.d[s].toFixed(1)}</span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Categorical */}
      <div className="bb-card">
        <div className="bb-title">CATEGORICAL DISTRIBUTIONS</div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {Object.entries(categorical_distributions).map(([col, dist]) => {
            const chartData = dist.labels.map((l, i) => ({
              name: col === "CD Account" ? (l === "0" ? "No" : "Yes") : l,
              Rejected: dist.refus[i],
              Accepted: dist.acceptation[i],
            }));
            return (
              <div key={col}>
                <p className="bb-mono text-[13px] font-medium mb-2" style={{ color: "var(--text-muted)" }}>{col}</p>
                <ResponsiveContainer width="100%" height={180}>
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={grid} />
                    <XAxis dataKey="name" tick={tx} />
                    <YAxis tick={tx} />
                    <Tooltip contentStyle={tt} />
                    <Legend wrapperStyle={{ fontSize: 12, fontFamily: "'JetBrains Mono'" }} />
                    <Bar dataKey="Rejected" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Accepted" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            );
          })}
        </div>
      </div>

      {/* Correlation matrix */}
      <div className="bb-card">
        <div className="bb-title">CORRELATION MATRIX</div>
        <div className="overflow-auto">
          <table className="bb-mono text-[12px] w-full">
            <thead>
              <tr>
                <th className="p-1.5 font-medium sticky left-0 z-10" style={{ background: "var(--bg-card)", color: "var(--amber)" }}></th>
                {correlation_matrix.labels.map((l) => (
                  <th key={l} className="p-1.5 font-medium whitespace-nowrap" style={{ color: "var(--amber)" }}>{l}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {correlation_matrix.labels.map((rowLabel, i) => (
                <tr key={rowLabel}>
                  <td className="p-1.5 font-medium sticky left-0 whitespace-nowrap" style={{ background: "var(--bg-card)", color: "var(--cyan)" }}>{rowLabel}</td>
                  {correlation_matrix.values[i].map((val, j) => {
                    const intensity = Math.abs(val);
                    const bg = val > 0
                      ? `rgba(34, 197, 94, ${intensity * 0.4})`
                      : `rgba(239, 68, 68, ${intensity * 0.4})`;
                    return (
                      <td key={j} className="p-1.5 text-center" style={{ backgroundColor: bg, color: intensity > 0.5 ? "var(--text-primary)" : "var(--text-muted)" }}>
                        {val.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
