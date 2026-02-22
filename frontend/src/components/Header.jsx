import React, { useState, useEffect } from "react";
import { Menu } from "lucide-react";

export default function Header({ status, sidebarOpen, onToggleSidebar }) {
  const [time, setTime] = useState(new Date());

  useEffect(() => {
    const t = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  return (
    <header
      className="flex items-center justify-between px-5 py-3"
      style={{ background: "var(--bg-secondary)", borderBottom: "1px solid var(--border)" }}
    >
      <div className="flex items-center gap-3">
        {!sidebarOpen && (
          <button
            onClick={onToggleSidebar}
            className="p-1 rounded hover:opacity-80"
            style={{ color: "var(--text-muted)" }}
          >
            <Menu size={18} />
          </button>
        )}
        <div className="flex items-center gap-2">
          <span
            className="bb-mono text-base font-bold tracking-wide"
            style={{ color: "var(--amber)" }}
          >
            BANK LOAN ANALYTICS
          </span>
          <span className="bb-mono text-[13px]" style={{ color: "var(--text-muted)" }}>
            // GMM ENGINE
          </span>
        </div>
      </div>

      <div className="flex items-center gap-5">
        {status.data_loaded && (
          <div className="flex items-center gap-4 bb-mono text-[13px]" style={{ color: "var(--text-muted)" }}>
            <span>
              ROWS <span style={{ color: "var(--cyan)" }}>{status.rows.toLocaleString()}</span>
            </span>
            <span style={{ color: "var(--border-accent)" }}>|</span>
            <span>
              COLS <span style={{ color: "var(--cyan)" }}>{status.columns}</span>
            </span>
            {status.gmm_trained && (
              <>
                <span style={{ color: "var(--border-accent)" }}>|</span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full pulse-dot" style={{ background: "var(--green)" }} />
                  <span style={{ color: "var(--green)" }}>GMM LIVE</span>
                </span>
              </>
            )}
          </div>
        )}

        <div className="bb-mono text-[13px]" style={{ color: "var(--text-muted)" }}>
          {time.toLocaleTimeString("en-US", { hour12: false })}
        </div>

        <div className="bb-mono text-[12px] px-3 py-1 rounded-sm" style={{ background: "var(--bg-tertiary)", color: "var(--text-muted)", border: "1px solid var(--border)" }}>
          MANSARE · SOUKROUMDE
        </div>
      </div>
    </header>
  );
}
