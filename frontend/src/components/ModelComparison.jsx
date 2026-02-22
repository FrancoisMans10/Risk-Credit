import React, { useState } from "react";
import { compareModels } from "../api/api";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  Cell, LineChart, Line, Legend,
} from "recharts";
import { Loader2, AlertTriangle, Play } from "lucide-react";

const MODELS = [
  "Logistic Regression", "Random Forest", "Gradient Boosting", "SVM", "Naive Bayes", "Decision Tree",
];

const COLORS = {
  GMM: "#f59e0b", "Logistic Regression": "#3b82f6", "Random Forest": "#22c55e",
  "Gradient Boosting": "#8b5cf6", SVM: "#ec4899", "Naive Bayes": "#06b6d4", "Decision Tree": "#f97316",
};

const tt = { backgroundColor: "#141c2b", border: "1px solid #1e2a3a", color: "#e2e8f0", fontSize: 13, fontFamily: "'JetBrains Mono', monospace" };
const grid = "#1e2a3a";
const tx = { fontSize: 12, fill: "#94a3b8", fontFamily: "'JetBrains Mono'" };

export default function ModelComparison({ trained }) {
  const [selected, setSelected] = useState(new Set(MODELS));
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);

  const toggle = (m) => setSelected((prev) => {
    const next = new Set(prev);
    next.has(m) ? next.delete(m) : next.add(m);
    return next;
  });

  const handleCompare = async () => {
    setLoading(true);
    try { setResults(await compareModels([...selected])); } catch {} finally { setLoading(false); }
  };

  if (!trained)
    return (
      <div className="flex items-center gap-2 bb-mono text-[14px] p-4" style={{ color: "var(--amber)", background: "var(--bg-secondary)", border: "1px solid var(--border)", borderRadius: 4 }}>
        <AlertTriangle size={16} /> TRAIN GMM FIRST
      </div>
    );

  return (
    <div className="space-y-4">
      {/* Selection */}
      <div className="bb-card">
        <div className="bb-title">SELECT MODELS</div>
        <div className="flex flex-wrap gap-2 mb-4">
          {MODELS.map((m) => (
            <button
              key={m}
              onClick={() => toggle(m)}
              className="bb-mono px-4 py-2 text-[13px] font-medium rounded-sm transition-all cursor-pointer"
              style={{
                background: selected.has(m) ? "var(--bg-tertiary)" : "transparent",
                border: `1px solid ${selected.has(m) ? COLORS[m] || "var(--amber)" : "var(--border)"}`,
                color: selected.has(m) ? COLORS[m] || "var(--amber)" : "var(--text-muted)",
              }}
            >
              {m}
            </button>
          ))}
        </div>
        <button onClick={handleCompare} disabled={loading || selected.size === 0} className="bb-btn text-[13px]">
          {loading ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
          RUN COMPARISON
        </button>
      </div>

      {results && (
        <>
          {/* Performance table */}
          <div className="bb-card">
            <div className="bb-title">PERFORMANCE TABLE</div>
            <div className="overflow-auto">
              <table className="w-full bb-mono text-[13px]">
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--border)" }}>
                    {["#", "MODEL", "ACC", "PREC", "REC", "F1", "AUC"].map((h) => (
                      <th key={h} className={`px-3 py-2 font-medium ${h === "MODEL" ? "text-left" : "text-right"}`} style={{ color: "var(--text-muted)" }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {results.table.map((r) => (
                    <tr key={r.model} style={{ borderBottom: "1px solid var(--border)", background: r.model === "GMM" ? "rgba(245,158,11,0.05)" : "transparent" }}>
                      <td className="px-3 py-2 text-center">
                        <span className="inline-flex items-center justify-center w-5 h-5 rounded-sm text-[11px] font-bold" style={{
                          background: r.rank === 1 ? "var(--amber)" : "var(--bg-tertiary)",
                          color: r.rank === 1 ? "#000" : "var(--text-muted)",
                        }}>{r.rank}</span>
                      </td>
                      <td className="px-3 py-2 font-medium" style={{ color: COLORS[r.model] || "var(--text-primary)" }}>{r.model}</td>
                      <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.accuracy.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.precision.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.recall.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.f1.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.auc.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* F1 */}
            <div className="bb-card">
              <div className="bb-title">F1-SCORE</div>
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={results.table} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke={grid} />
                  <XAxis type="number" domain={[0.5, 1]} tick={tx} />
                  <YAxis dataKey="model" type="category" width={140} tick={tx} />
                  <Tooltip contentStyle={tt} formatter={(v) => v.toFixed(4)} />
                  <Bar dataKey="f1" radius={[0, 3, 3, 0]}>
                    {results.table.map((r) => <Cell key={r.model} fill={COLORS[r.model] || "#3b82f6"} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* ROC */}
            <div className="bb-card">
              <div className="bb-title">ROC OVERLAY</div>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart>
                  <CartesianGrid strokeDasharray="3 3" stroke={grid} />
                  <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={tx} />
                  <YAxis type="number" domain={[0, 1]} tick={tx} />
                  <Tooltip contentStyle={tt} />
                  <Legend wrapperStyle={{ fontSize: 12, fontFamily: "'JetBrains Mono'" }} />
                  {Object.entries(results.details).map(([model, d]) => {
                    const pts = d.roc_curve.fpr.map((fpr, i) => ({
                      fpr: parseFloat(fpr.toFixed(3)),
                      tpr: parseFloat(d.roc_curve.tpr[i].toFixed(3)),
                    }));
                    return (
                      <Line key={model} data={pts} dataKey="tpr"
                        name={`${model} (${d.metrics.auc.toFixed(3)})`}
                        stroke={COLORS[model] || "#3b82f6"}
                        strokeWidth={model === "GMM" ? 2.5 : 1.5}
                        dot={false} />
                    );
                  })}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Confusion matrices */}
          <div className="bb-card">
            <div className="bb-title">CONFUSION MATRICES</div>
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              {Object.entries(results.details).map(([model, d]) => {
                const c = d.confusion_matrix;
                return (
                  <div key={model} className="p-3 rounded-sm" style={{
                    background: model === "GMM" ? "rgba(245,158,11,0.05)" : "var(--bg-tertiary)",
                    border: `1px solid ${model === "GMM" ? "rgba(245,158,11,0.3)" : "var(--border)"}`,
                  }}>
                    <p className="bb-mono text-[13px] text-center font-semibold mb-1" style={{ color: COLORS[model] }}>{model}</p>
                    <p className="bb-mono text-[12px] text-center mb-2" style={{ color: "var(--text-muted)" }}>F1={d.metrics.f1.toFixed(4)}</p>
                    <div className="grid grid-cols-2 gap-1 bb-mono text-[13px] text-center">
                      <div className="p-2 rounded-sm" style={{ background: "rgba(59,130,246,0.1)" }}>
                        <span className="font-bold" style={{ color: "var(--blue)" }}>{c[0][0]}</span>
                        <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>TN</p>
                      </div>
                      <div className="p-2 rounded-sm" style={{ background: "rgba(239,68,68,0.1)" }}>
                        <span className="font-bold" style={{ color: "var(--red)" }}>{c[0][1]}</span>
                        <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>FP</p>
                      </div>
                      <div className="p-2 rounded-sm" style={{ background: "rgba(239,68,68,0.1)" }}>
                        <span className="font-bold" style={{ color: "var(--red)" }}>{c[1][0]}</span>
                        <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>FN</p>
                      </div>
                      <div className="p-2 rounded-sm" style={{ background: "rgba(34,197,94,0.1)" }}>
                        <span className="font-bold" style={{ color: "var(--green)" }}>{c[1][1]}</span>
                        <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>TP</p>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
