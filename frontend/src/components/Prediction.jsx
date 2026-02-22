import React, { useState } from "react";
import { predict } from "../api/api";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from "recharts";
import { Loader2, AlertTriangle, Send } from "lucide-react";
import toast from "react-hot-toast";

const tt = { backgroundColor: "#141c2b", border: "1px solid #1e2a3a", color: "#e2e8f0", fontSize: 13, fontFamily: "'JetBrains Mono', monospace" };
const grid = "#1e2a3a";
const tx = { fontSize: 12, fill: "#94a3b8", fontFamily: "'JetBrains Mono'" };

const initialForm = {
  age: 35, experience: 10, income: 80, family: 2, ccavg: 2.5,
  education: 1, mortgage: 0, securities_account: 0,
  cd_account: 0, online: 1, creditcard: 0,
};

const eduLabels = { 1: "Undergrad", 2: "Graduate", 3: "Advanced" };

export default function Prediction({ trained }) {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const set = (k) => (e) => setForm({ ...form, [k]: parseFloat(e.target.value) || 0 });
  const toggle = (k) => () => setForm({ ...form, [k]: form[k] ? 0 : 1 });

  const handleSubmit = async () => {
    setLoading(true);
    try {
      const res = await predict(form);
      setResult(res);
    } catch (err) {
      toast.error(err.response?.data?.error || "Prediction error");
    } finally {
      setLoading(false);
    }
  };

  if (!trained)
    return (
      <div className="flex items-center gap-2 bb-mono text-[14px] p-4" style={{ color: "var(--amber)", background: "var(--bg-secondary)", border: "1px solid var(--border)", borderRadius: 4 }}>
        <AlertTriangle size={16} /> TRAIN GMM FIRST
      </div>
    );

  const RangeInput = ({ label, field, min, max, step = 1, unit = "" }) => (
    <div>
      <div className="flex justify-between items-baseline mb-1.5">
        <span className="bb-label">{label}</span>
        <span className="bb-mono text-[14px]" style={{ color: "var(--amber)" }}>{form[field]}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={form[field]} onChange={set(field)} className="w-full" />
    </div>
  );

  const Toggle = ({ label, field }) => (
    <button onClick={toggle(field)} className="flex items-center justify-between w-full px-3 py-2 rounded-sm bb-mono text-[13px]"
      style={{ background: form[field] ? "rgba(34,197,94,0.1)" : "var(--bg-tertiary)", border: `1px solid ${form[field] ? "rgba(34,197,94,0.3)" : "var(--border)"}`, color: form[field] ? "var(--green)" : "var(--text-muted)" }}>
      <span>{label}</span>
      <span>{form[field] ? "YES" : "NO"}</span>
    </button>
  );

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-3">
        {/* Demographics */}
        <div className="bb-card space-y-4">
          <div className="bb-title">DEMOGRAPHICS</div>
          <RangeInput label="AGE" field="age" min={18} max={70} />
          <RangeInput label="EXPERIENCE" field="experience" min={0} max={50} unit=" yr" />
          <div>
            <span className="bb-label">EDUCATION</span>
            <select value={form.education} onChange={set("education")} className="w-full mt-1.5 px-3 py-2 rounded-sm bb-mono text-[13px]"
              style={{ background: "var(--bg-tertiary)", border: "1px solid var(--border)", color: "var(--text-primary)" }}>
              <option value={1}>Undergrad</option>
              <option value={2}>Graduate</option>
              <option value={3}>Advanced/Professional</option>
            </select>
          </div>
          <RangeInput label="FAMILY" field="family" min={1} max={4} />
        </div>

        {/* Financial */}
        <div className="bb-card space-y-4">
          <div className="bb-title">FINANCIAL</div>
          <RangeInput label="INCOME" field="income" min={0} max={250} unit="K" />
          <RangeInput label="CC AVG" field="ccavg" min={0} max={10} step={0.1} unit="K" />
          <RangeInput label="MORTGAGE" field="mortgage" min={0} max={700} unit="K" />
        </div>

        {/* Banking */}
        <div className="bb-card space-y-4">
          <div className="bb-title">BANKING</div>
          <Toggle label="SECURITIES ACCT" field="securities_account" />
          <Toggle label="CD ACCOUNT" field="cd_account" />
          <Toggle label="ONLINE BANKING" field="online" />
          <Toggle label="CREDIT CARD" field="creditcard" />
        </div>
      </div>

      {/* Submit */}
      <div className="text-center">
        <button onClick={handleSubmit} disabled={loading} className="bb-btn text-[13px]">
          {loading ? <Loader2 className="animate-spin" size={14} /> : <Send size={14} />} RUN PREDICTION
        </button>
      </div>

      {/* Result */}
      {result && (
        <div className="space-y-3">
          {/* Prediction result */}
          <div className="bb-card" style={{ borderTop: `2px solid ${result.prediction === 1 ? "var(--green)" : "var(--red)"}` }}>
            <div className="flex items-center justify-between">
              <div>
                <p className="bb-label">PREDICTION</p>
                <p className="bb-mono text-2xl font-bold mt-1" style={{ color: result.prediction === 1 ? "var(--green)" : "var(--red)" }}>
                  {result.prediction === 1 ? "LOAN ACCEPTED" : "LOAN REJECTED"}
                </p>
                <p className="bb-mono text-[13px] mt-1.5" style={{ color: "var(--text-muted)" }}>
                  P(Accept) = {(result.prob_acceptance * 100).toFixed(1)}% · P(Reject) = {(result.prob_rejection * 100).toFixed(1)}%
                </p>
              </div>
              <div className="text-right">
                <p className="bb-label">LIKELIHOOD RATIO</p>
                <p className="bb-mono text-xl font-bold mt-1" style={{ color: "var(--amber)" }}>{result.likelihood_ratio}</p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            {/* Probabilities */}
            <div className="bb-card">
              <div className="bb-title">CLASS PROBABILITIES</div>
              <div style={{ height: 180 }}>
                <ResponsiveContainer>
                  <BarChart data={[
                    { name: "Reject", value: result.prob_rejection },
                    { name: "Accept", value: result.prob_acceptance },
                  ]}>
                    <CartesianGrid vertical={false} stroke={grid} />
                    <XAxis dataKey="name" tick={tx} axisLine={{ stroke: grid }} tickLine={false} />
                    <YAxis domain={[0, 1]} tick={tx} axisLine={{ stroke: grid }} tickLine={false} />
                    <Tooltip contentStyle={tt} formatter={(v) => (v * 100).toFixed(2) + "%"} />
                    <Bar dataKey="value" radius={[3, 3, 0, 0]}>
                      <Cell fill="#ef4444" />
                      <Cell fill="#22c55e" />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Log-likelihoods */}
            <div className="bb-card">
              <div className="bb-title">LOG-LIKELIHOODS</div>
              <div style={{ height: 180 }}>
                <ResponsiveContainer>
                  <BarChart data={[
                    { name: "Class 0", value: result.log_likelihood_0 },
                    { name: "Class 1", value: result.log_likelihood_1 },
                  ]}>
                    <CartesianGrid vertical={false} stroke={grid} />
                    <XAxis dataKey="name" tick={tx} axisLine={{ stroke: grid }} tickLine={false} />
                    <YAxis tick={tx} axisLine={{ stroke: grid }} tickLine={false} />
                    <Tooltip contentStyle={tt} formatter={(v) => v.toFixed(2)} />
                    <Bar dataKey="value" radius={[3, 3, 0, 0]}>
                      <Cell fill="#3b82f6" />
                      <Cell fill="#f59e0b" />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Component contributions */}
          {result.components && (
            <div className="grid grid-cols-2 gap-3">
              {[
                { key: "class_0", label: "CLASS 0 — REJECT COMPONENTS", color: "var(--blue)" },
                { key: "class_1", label: "CLASS 1 — ACCEPT COMPONENTS", color: "var(--amber)" },
              ].map(({ key, label, color }) => (
                result.components[key] && (
                  <div key={key} className="bb-card">
                    <div className="bb-title" style={{ color }}>{label}</div>
                    <div className="space-y-2">
                      {result.components[key].contributions.map((c, i) => (
                        <div key={i} className="flex items-center gap-3 bb-mono text-[13px]">
                          <span style={{ color: "var(--text-muted)", minWidth: 30 }}>C{i}</span>
                          <div className="flex-1 h-3 rounded-sm overflow-hidden" style={{ background: "var(--bg-tertiary)" }}>
                            <div className="h-full rounded-sm" style={{ width: `${(c * 100).toFixed(0)}%`, background: color }} />
                          </div>
                          <span style={{ color: "var(--text-secondary)", minWidth: 50, textAlign: "right" }}>{(c * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )
              ))}
            </div>
          )}

          {/* Client profile summary */}
          <div className="bb-card">
            <div className="bb-title">CLIENT PROFILE</div>
            <div className="grid grid-cols-4 gap-x-6 gap-y-1.5 bb-mono text-[13px]">
              {[
                ["AGE", form.age],
                ["EXP", `${form.experience} yr`],
                ["INCOME", `${form.income}K`],
                ["FAMILY", form.family],
                ["CC AVG", `${form.ccavg}K`],
                ["EDU", eduLabels[form.education]],
                ["MORTGAGE", `${form.mortgage}K`],
                ["SECURITIES", form.securities_account ? "Yes" : "No"],
                ["CD ACCT", form.cd_account ? "Yes" : "No"],
                ["ONLINE", form.online ? "Yes" : "No"],
                ["CC", form.creditcard ? "Yes" : "No"],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between py-1" style={{ borderBottom: "1px solid var(--border)" }}>
                  <span style={{ color: "var(--text-muted)" }}>{k}</span>
                  <span style={{ color: "var(--text-primary)" }}>{v}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
