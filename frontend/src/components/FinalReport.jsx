import React, { useEffect, useState } from "react";
import { getReport } from "../api/api";
import { Loader2, AlertTriangle, Download } from "lucide-react";

export default function FinalReport({ trained }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!trained) return;
    setLoading(true);
    getReport()
      .then(setData)
      .catch((err) => setError(err.response?.data?.error || "Error"))
      .finally(() => setLoading(false));
  }, [trained]);

  if (!trained)
    return (
      <div className="flex items-center gap-2 bb-mono text-[14px] p-4" style={{ color: "var(--amber)", background: "var(--bg-secondary)", border: "1px solid var(--border)", borderRadius: 4 }}>
        <AlertTriangle size={16} /> TRAIN GMM & RUN COMPARISON FIRST
      </div>
    );

  if (loading) return <div className="flex items-center justify-center h-64"><Loader2 className="animate-spin" size={24} style={{ color: "var(--amber)" }} /></div>;

  if (error)
    return (
      <div className="flex items-center gap-2 bb-mono text-[14px] p-4" style={{ color: "var(--red)", background: "var(--bg-secondary)", border: "1px solid var(--border)", borderRadius: 4 }}>
        <AlertTriangle size={16} /> {error}
      </div>
    );

  if (!data) return null;

  const { best_model, gmm, gmm_rank, total_models, dataset, table } = data;

  const handleDownloadCSV = () => {
    const headers = "Rank,Model,Accuracy,Precision,Recall,F1,AUC\n";
    const rows = table.map((r) => `${r.rank},${r.model},${r.accuracy},${r.precision},${r.recall},${r.f1},${r.auc}`).join("\n");
    const blob = new Blob([headers + rows], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "model_report.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      {/* Summary cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="bb-card" style={{ borderTop: "2px solid var(--green)" }}>
          <p className="bb-label">BEST MODEL</p>
          <p className="bb-mono text-lg font-bold mt-1" style={{ color: "var(--green)" }}>{best_model.model}</p>
          <div className="mt-3 space-y-1 bb-mono text-[13px]">
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>F1</span><span style={{ color: "var(--text-primary)" }}>{best_model.f1.toFixed(4)}</span></div>
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>ACC</span><span style={{ color: "var(--text-primary)" }}>{best_model.accuracy.toFixed(4)}</span></div>
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>AUC</span><span style={{ color: "var(--text-primary)" }}>{best_model.auc.toFixed(4)}</span></div>
          </div>
        </div>

        <div className="bb-card" style={{ borderTop: "2px solid var(--amber)" }}>
          <p className="bb-label">GMM MODEL</p>
          <p className="bb-mono text-lg font-bold mt-1" style={{ color: "var(--amber)" }}>RANK {gmm_rank}/{total_models}</p>
          <div className="mt-3 space-y-1 bb-mono text-[13px]">
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>F1</span><span style={{ color: "var(--text-primary)" }}>{gmm.f1.toFixed(4)}</span></div>
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>ACC</span><span style={{ color: "var(--text-primary)" }}>{gmm.accuracy.toFixed(4)}</span></div>
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>AUC</span><span style={{ color: "var(--text-primary)" }}>{gmm.auc.toFixed(4)}</span></div>
          </div>
        </div>

        <div className="bb-card" style={{ borderTop: "2px solid var(--cyan)" }}>
          <p className="bb-label">DATASET</p>
          <p className="bb-mono text-lg font-bold mt-1" style={{ color: "var(--cyan)" }}>{dataset.n_clients.toLocaleString()}</p>
          <div className="mt-3 space-y-1 bb-mono text-[13px]">
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>ACCEPT</span><span style={{ color: "var(--text-primary)" }}>{dataset.acceptance_rate}%</span></div>
            <div className="flex justify-between"><span style={{ color: "var(--text-muted)" }}>VARS</span><span style={{ color: "var(--text-primary)" }}>{dataset.n_variables}</span></div>
          </div>
        </div>
      </div>

      {/* Conclusions */}
      <div className="bb-card">
        <div className="bb-title">KEY FINDINGS</div>
        <div className="bb-mono text-[13px] space-y-4" style={{ color: "var(--text-secondary)" }}>
          <p>
            Out of <span style={{ color: "var(--text-primary)" }}>{total_models}</span> models,{" "}
            <span style={{ color: "var(--green)" }}>{best_model.model}</span> leads with F1={" "}
            <span style={{ color: "var(--green)" }}>{best_model.f1.toFixed(4)}</span>. GMM ranks{" "}
            <span style={{ color: "var(--amber)" }}>{gmm_rank}th</span> with a delta of{" "}
            <span style={{ color: "var(--red)" }}>{(best_model.f1 - gmm.f1).toFixed(4)}</span>.
          </p>

          <div className="grid grid-cols-2 gap-3">
            <div className="p-3 rounded-sm" style={{ background: "rgba(34,197,94,0.05)", border: "1px solid rgba(34,197,94,0.2)" }}>
              <p className="font-semibold mb-2" style={{ color: "var(--green)" }}>+ STRENGTHS</p>
              <ul className="space-y-1 ml-2" style={{ color: "var(--text-secondary)" }}>
                <li>• Interpretable probabilistic approach</li>
                <li>• Explicit class distribution modelling</li>
                <li>• Strong AUC ({gmm.auc.toFixed(4)})</li>
              </ul>
            </div>
            <div className="p-3 rounded-sm" style={{ background: "rgba(239,68,68,0.05)", border: "1px solid rgba(239,68,68,0.2)" }}>
              <p className="font-semibold mb-2" style={{ color: "var(--red)" }}>- LIMITATIONS</p>
              <ul className="space-y-1 ml-2" style={{ color: "var(--text-secondary)" }}>
                <li>• Lower than ensemble models</li>
                <li>• Gaussian assumption</li>
                <li>• Generative approach</li>
              </ul>
            </div>
          </div>

          <div className="p-3 rounded-sm" style={{ background: "var(--bg-tertiary)", border: "1px solid var(--border)" }}>
            <p className="font-semibold mb-2" style={{ color: "var(--amber)" }}>RECOMMENDATIONS</p>
            <ul className="space-y-1 ml-2">
              <li>• <span style={{ color: "var(--text-primary)" }}>Production:</span> Use {best_model.model}</li>
              <li>• <span style={{ color: "var(--text-primary)" }}>Analysis:</span> GMM for data structure understanding</li>
              <li>• <span style={{ color: "var(--text-primary)" }}>Next:</span> Hyperparameter tuning, feature eng.</li>
            </ul>
          </div>
        </div>
      </div>

      {/* Summary table */}
      <div className="bb-card">
        <div className="bb-title">SUMMARY TABLE</div>
        <table className="w-full bb-mono text-[13px]">
          <thead>
            <tr style={{ borderBottom: "1px solid var(--border)" }}>
              {["#", "MODEL", "ACC", "F1", "AUC"].map((h) => (
                <th key={h} className={`px-3 py-2 font-medium ${h === "MODEL" ? "text-left" : "text-right"}`} style={{ color: "var(--text-muted)" }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.map((r) => (
              <tr key={r.model} style={{ borderBottom: "1px solid var(--border)", background: r.model === "GMM" ? "rgba(245,158,11,0.05)" : "transparent" }}>
                <td className="px-3 py-2 text-right" style={{ color: "var(--text-muted)" }}>{r.rank}</td>
                <td className="px-3 py-2" style={{ color: r.model === "GMM" ? "var(--amber)" : "var(--text-primary)" }}>{r.model}</td>
                <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.accuracy.toFixed(4)}</td>
                <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.f1.toFixed(4)}</td>
                <td className="px-3 py-2 text-right" style={{ color: "var(--text-secondary)" }}>{r.auc.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Download */}
      <div className="text-center">
        <button onClick={handleDownloadCSV} className="bb-btn-outline text-[13px]">
          <Download size={14} /> EXPORT CSV
        </button>
      </div>
    </div>
  );
}
