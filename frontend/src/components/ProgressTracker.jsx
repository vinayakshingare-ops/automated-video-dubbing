import React from "react";

const STAGES = [
  { key: "download", label: "1. Download" },
  { key: "transcribe", label: "2. Transcribe" },
  { key: "translate", label: "3. Translate" },
  { key: "synthesize", label: "4. Synthesize" },
  { key: "mix", label: "5. Mix & Render" },
];

export default function ProgressTracker({ job }) {
  if (!job) {
    return (
      <div className="empty-state">
        Start a dubbing job on the left to watch live stage progress and terminal logs here.
      </div>
    );
  }

  const currentIdx = STAGES.findIndex((s) => s.key === job.stage);

  return (
    <div className="card-padded">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h2 style={{ margin: 0, fontSize: "1.05rem" }}>Live Pipeline Progress</h2>
        <span style={{ fontWeight: 700, color: "#2563eb" }}>{job.progress || 0}%</span>
      </div>

      <div className="progress-bar-track">
        <div className="progress-bar-fill" style={{ width: `${job.progress || 0}%` }} />
      </div>

      <div className="steps-row">
        {STAGES.map((stage, idx) => {
          const isDone = job.status === "completed" || (currentIdx > idx && job.status !== "failed");
          const isActive = job.status === "processing" && currentIdx === idx;
          return (
            <div
              key={stage.key}
              className={`step-pill ${isDone ? "done" : ""} ${isActive ? "active" : ""}`}
            >
              {stage.label}
            </div>
          );
        })}
      </div>

      <p style={{ margin: "0 0 0.75rem", color: "#475569", fontSize: "0.86rem" }}>
        {job.message || "Waiting..."}
      </p>

      {job.logs?.length > 0 && (
        <div className="log-box">{job.logs.join("\n")}</div>
      )}

      {job.status === "failed" && (
        <div className="error-banner" style={{ marginTop: "0.85rem" }}>
          <strong>Dubbing failed:</strong> {job.error || "Unknown error"}
        </div>
      )}
    </div>
  );
}
