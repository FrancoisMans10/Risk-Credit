import React, { useState, useRef } from "react";
import { Upload, Settings, Brain, ChevronLeft, RotateCcw, Check, Loader2 } from "lucide-react";

export default function Sidebar({
  status, loading, sidebarOpen, onToggle, onUpload, onPreprocess, onTrainGMM, onReset,
}) {
  const [useSmote, setUseSmote] = useState(true);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      console.log("File selected:", file.name, file.type, file.size);
      onUpload(file);
    }
    // Reset input so same file can be re-selected
    e.target.value = "";
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files[0];
    if (file) {
      console.log("File dropped:", file.name, file.type, file.size);
      onUpload(file);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  };

  if (!sidebarOpen) return null;

  const Step = ({ number, label, done, active, children }) => (
    <div className="mb-5">
      <div className="flex items-center gap-2.5 mb-2.5">
        <span
          className="bb-mono w-6 h-6 rounded-sm flex items-center justify-center text-[12px] font-bold"
          style={{
            background: done ? "var(--green)" : active ? "var(--amber)" : "var(--bg-tertiary)",
            color: done || active ? "#000" : "var(--text-muted)",
            border: `1px solid ${done ? "var(--green)" : active ? "var(--amber)" : "var(--border)"}`,
          }}
        >
          {done ? <Check size={12} /> : number}
        </span>
        <span
          className="bb-mono text-[13px] font-medium uppercase tracking-wider"
          style={{ color: done ? "var(--green)" : active ? "var(--amber)" : "var(--text-muted)" }}
        >
          {label}
        </span>
      </div>
      <div className="ml-8">{children}</div>
    </div>
  );

  return (
    <aside
      className="w-72 flex flex-col h-full shrink-0"
      style={{ background: "var(--bg-secondary)", borderRight: "1px solid var(--border)" }}
    >
      {/* Header */}
      <div
        className="flex items-center justify-between px-4 py-3"
        style={{ borderBottom: "1px solid var(--border)" }}
      >
        <span className="bb-mono text-[13px] font-semibold uppercase tracking-widest" style={{ color: "var(--amber)" }}>
          Workflow
        </span>
        <button onClick={onToggle} className="p-1 rounded hover:opacity-70" style={{ color: "var(--text-muted)" }}>
          <ChevronLeft size={16} />
        </button>
      </div>

      {/* Steps */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        <Step number={1} label="Load Dataset" done={status.data_loaded} active={!status.data_loaded}>
          {!status.data_loaded ? (
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => !loading && fileInputRef.current?.click()}
              className="border border-dashed rounded-sm p-4 text-center cursor-pointer transition-all"
              style={{
                borderColor: dragActive ? "var(--amber)" : "var(--border-accent)",
                background: dragActive ? "rgba(245, 158, 11, 0.05)" : "var(--bg-tertiary)",
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".xlsx,.xls,.csv"
                onChange={handleFileSelect}
                style={{ display: "none" }}
              />
              <Upload size={22} className="mx-auto mb-2" style={{ color: "var(--text-muted)" }} />
              <p className="bb-mono text-[13px]" style={{ color: "var(--text-muted)" }}>
                {dragActive ? "DROP HERE" : "DRAG .XLSX / .CSV"}
              </p>
              <p className="bb-mono text-[12px] mt-1.5" style={{ color: "var(--border-accent)" }}>
                or click to browse
              </p>
              {loading && (
                <Loader2 size={16} className="animate-spin mx-auto mt-2" style={{ color: "var(--amber)" }} />
              )}
            </div>
          ) : (
            <div className="bb-mono text-[13px] flex items-center gap-2" style={{ color: "var(--green)" }}>
              <span className="w-2 h-2 rounded-full" style={{ background: "var(--green)" }} />
              {status.rows.toLocaleString()} rows × {status.columns} cols
            </div>
          )}
        </Step>

        <Step
          number={2}
          label="Preprocess"
          done={status.preprocessing_done}
          active={status.data_loaded && !status.preprocessing_done}
        >
          {status.data_loaded && !status.preprocessing_done && (
            <div className="space-y-3">
              <label className="flex items-center gap-2.5 bb-mono text-[13px] cursor-pointer" style={{ color: "var(--text-secondary)" }}>
                <input
                  type="checkbox"
                  checked={useSmote}
                  onChange={(e) => setUseSmote(e.target.checked)}
                />
                SMOTE BALANCING
              </label>
              <button onClick={() => onPreprocess(useSmote)} disabled={loading} className="bb-btn w-full text-[13px]">
                {loading ? <Loader2 size={14} className="animate-spin" /> : <Settings size={14} />}
                PREPROCESS
              </button>
            </div>
          )}
          {status.preprocessing_done && (
            <span className="bb-mono text-[13px] flex items-center gap-2" style={{ color: "var(--green)" }}>
              <span className="w-2 h-2 rounded-full" style={{ background: "var(--green)" }} />
              COMPLETE
            </span>
          )}
        </Step>

        <Step
          number={3}
          label="Train GMM"
          done={status.gmm_trained}
          active={status.preprocessing_done && !status.gmm_trained}
        >
          {status.preprocessing_done && !status.gmm_trained && (
            <button onClick={onTrainGMM} disabled={loading} className="bb-btn w-full text-[13px]">
              {loading ? <Loader2 size={14} className="animate-spin" /> : <Brain size={14} />}
              TRAIN MODEL
            </button>
          )}
          {status.gmm_trained && (
            <span className="bb-mono text-[13px] flex items-center gap-2" style={{ color: "var(--green)" }}>
              <span className="w-2 h-2 rounded-full pulse-dot" style={{ background: "var(--green)" }} />
              MODEL LIVE
            </span>
          )}
        </Step>

        <Step number={4} label="Analyze" done={false} active={status.gmm_trained}>
          <p className="bb-mono text-[13px]" style={{ color: "var(--text-muted)" }}>
            {status.gmm_trained ? "USE TABS →" : "AWAITING GMM"}
          </p>
        </Step>
      </div>

      {/* Reset */}
      <div className="px-4 py-3" style={{ borderTop: "1px solid var(--border)" }}>
        <button onClick={onReset} disabled={loading} className="bb-btn-outline w-full text-[13px]" style={{ color: "var(--red)", borderColor: "rgba(239,68,68,0.3)" }}>
          <RotateCcw size={14} />
          RESET
        </button>
      </div>
    </aside>
  );
}
