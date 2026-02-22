import React, { useState, useEffect, useCallback } from "react";
import { Toaster, toast } from "react-hot-toast";
import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import Welcome from "./components/Welcome";
import DataExploration from "./components/DataExploration";
import EDA from "./components/EDA";
import GMMResults from "./components/GMMResults";
import ModelComparison from "./components/ModelComparison";
import FinalReport from "./components/FinalReport";
import Prediction from "./components/Prediction";
import { getStatus, uploadFile, preprocess, trainGMM, resetApp } from "./api/api";

const TABS = [
  { id: "exploration", label: "DATA" },
  { id: "eda", label: "EDA" },
  { id: "gmm", label: "GMM" },
  { id: "comparison", label: "COMPARE" },
  { id: "report", label: "REPORT" },
  { id: "prediction", label: "PREDICT" },
];

function App() {
  const [status, setStatus] = useState({
    data_loaded: false,
    preprocessing_done: false,
    gmm_trained: false,
    rows: 0,
    columns: 0,
  });
  const [activeTab, setActiveTab] = useState("exploration");
  const [loading, setLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const refreshStatus = useCallback(async () => {
    try {
      const s = await getStatus();
      setStatus(s);
    } catch (err) {
      console.error("Backend not reachable:", err);
    }
  }, []);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  const handleUpload = async (file) => {
    console.log("handleUpload called with file:", file.name, file.type, file.size);
    setLoading(true);
    try {
      const result = await uploadFile(file);
      console.log("Upload success:", result);
      toast.success("Dataset loaded successfully");
      await refreshStatus();
    } catch (err) {
      console.error("Upload error:", err);
      toast.error(err.response?.data?.error || "Upload failed — check console");
    } finally {
      setLoading(false);
    }
  };

  const handlePreprocess = async (useSmote) => {
    setLoading(true);
    try {
      await preprocess(useSmote);
      toast.success("Preprocessing complete");
      await refreshStatus();
    } catch (err) {
      toast.error(err.response?.data?.error || "Preprocessing error");
    } finally {
      setLoading(false);
    }
  };

  const handleTrainGMM = async () => {
    setLoading(true);
    try {
      await trainGMM();
      toast.success("GMM trained successfully");
      await refreshStatus();
    } catch (err) {
      toast.error(err.response?.data?.error || "Training error");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    setLoading(true);
    try {
      await resetApp();
      setStatus({
        data_loaded: false,
        preprocessing_done: false,
        gmm_trained: false,
        rows: 0,
        columns: 0,
      });
      setActiveTab("exploration");
      toast.success("Reset complete");
    } catch {
      toast.error("Reset failed");
    } finally {
      setLoading(false);
    }
  };

  const renderTab = () => {
    if (!status.data_loaded) return <Welcome />;
    switch (activeTab) {
      case "exploration": return <DataExploration />;
      case "eda": return <EDA />;
      case "gmm": return <GMMResults trained={status.gmm_trained} />;
      case "comparison": return <ModelComparison trained={status.gmm_trained} />;
      case "report": return <FinalReport trained={status.gmm_trained} />;
      case "prediction": return <Prediction trained={status.gmm_trained} />;
      default: return <Welcome />;
    }
  };

  return (
    <div className="flex h-screen overflow-hidden" style={{ background: "var(--bg-primary)" }}>
      <Toaster
        position="top-right"
        toastOptions={{
          style: {
            fontSize: "14px",
            fontFamily: "'JetBrains Mono', monospace",
            background: "#141c2b",
            color: "#e2e8f0",
            border: "1px solid #1e2a3a",
            borderRadius: "4px",
          },
          success: { iconTheme: { primary: "#22c55e", secondary: "#000" } },
          error: { iconTheme: { primary: "#ef4444", secondary: "#000" } },
        }}
      />

      <Sidebar
        status={status}
        loading={loading}
        sidebarOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
        onUpload={handleUpload}
        onPreprocess={handlePreprocess}
        onTrainGMM={handleTrainGMM}
        onReset={handleReset}
      />

      <div className="flex-1 flex flex-col overflow-hidden">
        <Header
          status={status}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen(!sidebarOpen)}
        />

        {status.data_loaded && (
          <nav className="flex px-3 gap-0" style={{ background: "var(--bg-secondary)", borderBottom: "1px solid var(--border)" }}>
            {TABS.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className="bb-mono px-5 py-2.5 text-[13px] font-medium transition-colors relative"
                style={{
                  color: activeTab === tab.id ? "var(--amber)" : "var(--text-muted)",
                  background: activeTab === tab.id ? "var(--bg-tertiary)" : "transparent",
                  borderTop: activeTab === tab.id ? "2px solid var(--amber)" : "2px solid transparent",
                }}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        )}

        <main className="flex-1 overflow-y-auto p-5">{renderTab()}</main>
      </div>
    </div>
  );
}

export default App;
