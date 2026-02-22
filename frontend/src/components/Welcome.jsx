import React from "react";
import { Upload, Settings, Brain, BarChart3, FileText, Target } from "lucide-react";

const steps = [
  { icon: <Upload size={18} />, label: "LOAD", desc: "Import Excel / CSV dataset" },
  { icon: <Settings size={18} />, label: "PREP", desc: "Normalize & SMOTE balance" },
  { icon: <Brain size={18} />, label: "GMM", desc: "Gaussian Mixture Model" },
  { icon: <BarChart3 size={18} />, label: "BENCH", desc: "Compare 7 classifiers" },
  { icon: <FileText size={18} />, label: "REPORT", desc: "Analysis & recommendations" },
  { icon: <Target size={18} />, label: "PREDICT", desc: "Real-time credit scoring" },
];

export default function Welcome() {
  return (
    <div className="max-w-4xl mx-auto py-8">
      {/* Title */}
      <div className="mb-10">
        <div className="flex items-center gap-3 mb-3">
          <span className="w-2 h-10" style={{ background: "var(--amber)" }} />
          <h1 className="bb-mono text-xl font-bold tracking-wide" style={{ color: "var(--amber)" }}>
            BANK LOAN ANALYTICS
          </h1>
        </div>
        <p className="bb-mono text-[14px] ml-5" style={{ color: "var(--text-muted)" }}>
          Credit eligibility prediction using Gaussian Mixture Models
        </p>
      </div>

      {/* Pipeline */}
      <div className="bb-panel mb-8">
        <div className="bb-title">PIPELINE</div>
        <div className="grid grid-cols-3 md:grid-cols-6 gap-4">
          {steps.map((s, i) => (
            <div
              key={i}
              className="p-4 rounded-sm text-center"
              style={{ background: "var(--bg-tertiary)", border: "1px solid var(--border)" }}
            >
              <div className="flex justify-center mb-2" style={{ color: "var(--amber)" }}>{s.icon}</div>
              <p className="bb-mono text-[13px] font-semibold mb-1" style={{ color: "var(--text-primary)" }}>
                {s.label}
              </p>
              <p className="bb-mono text-[12px]" style={{ color: "var(--text-muted)" }}>{s.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Info panels */}
      <div className="grid grid-cols-3 gap-4 mb-8">
        <div className="bb-panel">
          <div className="bb-title">MODELS</div>
          <div className="space-y-2">
            {["GMM (Primary)", "Logistic Regression", "Random Forest", "Gradient Boosting", "SVM", "Naive Bayes", "Decision Tree"].map((m, i) => (
              <div key={m} className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full" style={{ background: i === 0 ? "var(--amber)" : "var(--text-muted)" }} />
                <span className="bb-mono text-[13px]" style={{ color: i === 0 ? "var(--amber)" : "var(--text-secondary)" }}>{m}</span>
              </div>
            ))}
          </div>
        </div>
        <div className="bb-panel">
          <div className="bb-title">METRICS</div>
          <div className="space-y-2">
            {["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC", "Confusion Matrix"].map((m) => (
              <div key={m} className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full" style={{ background: "var(--cyan)" }} />
                <span className="bb-mono text-[13px]" style={{ color: "var(--text-secondary)" }}>{m}</span>
              </div>
            ))}
          </div>
        </div>
        <div className="bb-panel">
          <div className="bb-title">FEATURES</div>
          <div className="space-y-2">
            {["Real-time prediction", "GMM component analysis", "Custom SMOTE impl.", "CSV export", "Per-class GMM fitting", "Log-likelihood scoring"].map((m) => (
              <div key={m} className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full" style={{ background: "var(--green)" }} />
                <span className="bb-mono text-[13px]" style={{ color: "var(--text-secondary)" }}>{m}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Prompt */}
      <div className="bb-mono text-[14px] text-center" style={{ color: "var(--text-muted)" }}>
        <span style={{ color: "var(--amber)" }}>←</span> LOAD DATASET IN SIDEBAR TO BEGIN
      </div>
    </div>
  );
}
