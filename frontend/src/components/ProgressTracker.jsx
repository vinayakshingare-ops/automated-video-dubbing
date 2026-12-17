import React from "react";

const PIPELINE_STEPS = [
  { key: "download", label: "1. Download" },
  { key: "transcribe", label: "2. Transcribe" },
  { key: "translate", label: "3. Translate" },
  { key: "synthesize", label: "4. Synthesize" },
  { key: "mix", label: "5. Mix & Render" },
];

export default function ProgressTracker({ job }) {
  if (!job) return null;

  const currentIdx = PIPELINE_STEPS.findIndex((s) => s.key === job.step);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <strong>Pipeline Progress</strong>
        <span>{job.percent ?? 0}%</span>
      </div>

      <div className="progress-bar-track">
        <div className="progress-bar-fill" style={{ width: `${job.percent ?? 0}%` }} />
      </div>

      <div className="steps-row">
        {PIPELINE_STEPS.map((s, idx) => {
          const isDone = job.status === "completed" || (currentIdx > idx && currentIdx !== -1);
          const isActive = job.step === s.key && job.status === "processing";
          return (
            <div
              key={s.key}
              className={`step-pill ${isDone ? "done" : ""} ${isActive ? "active" : ""}`}
            >
              {s.label}
            </div>
          );
        })}
      </div>

      <p style={{ margin: "0.5rem 0 0.75rem", color: "#cbd5e1", fontSize: "0.9rem" }}>
        {job.message}
      </p>

      {job.logs?.length > 0 && (
        <div className="log-box">{job.logs.slice(-25).join("\n")}</div>
      )}

      {job.status === "failed" && (
        <div className="error-banner">
          <strong>Dubbing failed:</strong> {job.error || "Unknown error"}
        </div>
      )}
    </div>
  );
}
