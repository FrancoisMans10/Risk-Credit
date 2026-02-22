import React, { useEffect, useState } from "react";
import { getGMMResults } from "../api/api";
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from "recharts";
import { Loader2, AlertTriangle } from "lucide-react";

const tt = { backgroundColor: "#141c2b", border: "1px solid #1e2a3a", color: "#e2e8f0", fontSize: 13, fontFamily: "'JetBrains Mono', monospace" };
const grid = "#1e2a3a";
const tx = { fontSize: 12, fill: "#94a3b8", fontFamily: "'JetBrains Mono'" };

export default function GMMResults({ trained }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!trained) return;
    setLoading(true);
    getGMMResults().then(setData).catch(() => {}).finally(() => setLoading(false));
  }, [trained]);

  if (!trained)
    return (
      <div className="flex items-center gap-2 bb-mono text-[14px] p-4" style={{ color: "var(--amber)", background: "var(--bg-secondary)", border: "1px solid var(--border)", borderRadius: 4 }}>
        <AlertTriangle size={16} /> TRAIN GMM MODEL FIRST
      </div>
    );

  if (loading) return <div className="flex items-center justify-center h-64"><Loader2 className="animate-spin" size={24} style={{ color: "var(--amber)" }} /></div>;
  if (!data) return null;

  const { metrics, confusion_matrix: cm, roc_curve, classification_report } = data;

  const rocData = roc_curve.fpr.map((fpr, i) => ({
    fpr: parseFloat(fpr.toFixed(4)),
    tpr: parseFloat(roc_curve.tpr[i].toFixed(4)),
  }));

  return (
    <div className="space-y-4">
      {/* Principle */}
      <div className="bb-card" style={{ borderLeft: "3px solid var(--amber)" }}>
        <p className="bb-mono text-[13px]" style={{ color: "var(--text-muted)" }}>
          <span style={{ color: "var(--amber)" }}>GMM ENGINE</span> — Separate GMM per class. Classification via log-likelihood comparison.
          The class with higher probability wins.
        </p>
      </div>

      {/* Metrics */}
      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "ACCURACY", value: metrics.accuracy },
          { label: "PRECISION", value: metrics.precision },
          { label: "RECALL", value: metrics.recall },
          { label: "F1-SCORE", value: metrics.f1 },
          { label: "AUC", value: metrics.auc },
        ].map((m) => (
          <div key={m.label} className="bb-card text-center">
            <p className="bb-label">{m.label}</p>
            <p className="bb-mono text-xl font-bold mt-1" style={{ color: "var(--amber)" }}>{m.value.toFixed(4)}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Confusion matrix */}
        <div className="bb-card">
          <div className="bb-title">CONFUSION MATRIX</div>
          <div className="flex justify-center">
            <div className="grid grid-cols-3 gap-0 text-center bb-mono text-[14px]">
              <div />
              <div className="p-3" style={{ color: "var(--text-muted)" }}>PRED 0</div>
              <div className="p-3" style={{ color: "var(--text-muted)" }}>PRED 1</div>
              <div className="p-3 text-right" style={{ color: "var(--text-muted)" }}>ACT 0</div>
              <div className="p-5 rounded-tl-sm" style={{ background: "rgba(59, 130, 246, 0.15)", border: "1px solid var(--border)" }}>
                <span className="text-2xl font-bold" style={{ color: "var(--blue)" }}>{cm[0][0]}</span>
                <p className="text-[12px] mt-1" style={{ color: "var(--text-muted)" }}>TN</p>
              </div>
              <div className="p-5 rounded-tr-sm" style={{ background: "rgba(239, 68, 68, 0.1)", border: "1px solid var(--border)" }}>
                <span className="text-2xl font-bold" style={{ color: "var(--red)" }}>{cm[0][1]}</span>
                <p className="text-[12px] mt-1" style={{ color: "var(--text-muted)" }}>FP</p>
              </div>
              <div className="p-3 text-right" style={{ color: "var(--text-muted)" }}>ACT 1</div>
              <div className="p-5 rounded-bl-sm" style={{ background: "rgba(239, 68, 68, 0.1)", border: "1px solid var(--border)" }}>
                <span className="text-2xl font-bold" style={{ color: "var(--red)" }}>{cm[1][0]}</span>
                <p className="text-[12px] mt-1" style={{ color: "var(--text-muted)" }}>FN</p>
              </div>
              <div className="p-5 rounded-br-sm" style={{ background: "rgba(34, 197, 94, 0.15)", border: "1px solid var(--border)" }}>
                <span className="text-2xl font-bold" style={{ color: "var(--green)" }}>{cm[1][1]}</span>
                <p className="text-[12px] mt-1" style={{ color: "var(--text-muted)" }}>TP</p>
              </div>
            </div>
          </div>
        </div>

        {/* ROC */}
        <div className="bb-card">
          <div className="bb-title">ROC CURVE — AUC {metrics.auc.toFixed(4)}</div>
          <ResponsiveContainer width="100%" height={260}>
            <AreaChart data={rocData}>
              <CartesianGrid strokeDasharray="3 3" stroke={grid} />
              <XAxis dataKey="fpr" tick={tx} />
              <YAxis tick={tx} />
              <Tooltip contentStyle={tt} formatter={(v) => v.toFixed(4)} />
              <Area type="monotone" dataKey="tpr" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.1} strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Classification report */}
      <div className="bb-card">
        <div className="bb-title">CLASSIFICATION REPORT</div>
        <table className="w-full bb-mono text-[14px]">
          <thead>
            <tr style={{ borderBottom: "1px solid var(--border)" }}>
              <th className="px-4 py-2 text-left font-medium" style={{ color: "var(--amber)" }}>CLASS</th>
              <th className="px-4 py-2 text-right font-medium" style={{ color: "var(--text-muted)" }}>PREC</th>
              <th className="px-4 py-2 text-right font-medium" style={{ color: "var(--text-muted)" }}>REC</th>
              <th className="px-4 py-2 text-right font-medium" style={{ color: "var(--text-muted)" }}>F1</th>
              <th className="px-4 py-2 text-right font-medium" style={{ color: "var(--text-muted)" }}>SUP</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(classification_report)
              .filter(([k]) => !["accuracy", "macro avg", "weighted avg"].includes(k))
              .map(([k, v]) => (
                <tr key={k} style={{ borderBottom: "1px solid var(--border)" }}>
                  <td className="px-4 py-2" style={{ color: "var(--cyan)" }}>{k}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{v.precision?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{v.recall?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{v["f1-score"]?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{v.support}</td>
                </tr>
              ))}
            {["macro avg", "weighted avg"].map((k) =>
              classification_report[k] && (
                <tr key={k} style={{ borderBottom: "1px solid var(--border)", background: "var(--bg-tertiary)" }}>
                  <td className="px-4 py-2 font-medium" style={{ color: "var(--amber)" }}>{k}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-primary)" }}>{classification_report[k].precision?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-primary)" }}>{classification_report[k].recall?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-primary)" }}>{classification_report[k]["f1-score"]?.toFixed(4)}</td>
                  <td className="px-4 py-2 text-right" style={{ color: "var(--text-primary)" }}>{classification_report[k].support}</td>
                </tr>
              )
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
