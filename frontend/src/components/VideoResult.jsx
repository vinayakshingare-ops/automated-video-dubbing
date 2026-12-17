import React from "react";

export default function VideoResult({ job }) {
  if (!job || job.status !== "completed") return null;

  const streamUrl = `/api/jobs/${job.id}/video`;
  const downloadUrl = `/api/jobs/${job.id}/video?download=1`;

  return (
    <div className="card-padded" style={{ borderTop: "1px solid #e2e8f0" }}>
      <h2 style={{ margin: "0 0 0.75rem", fontSize: "1.05rem" }}>Dubbed Video Ready</h2>
      <video
        controls
        src={streamUrl}
        style={{ width: "100%", borderRadius: "10px", background: "#000", marginBottom: "0.75rem" }}
      />
      <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
        <a className="btn-outline" href={downloadUrl} download={job.outputFilename || "dubbed_video.mp4"}>
          ⬇ Download MP4
        </a>
        <span style={{ color: "#64748b", fontSize: "0.82rem" }}>
          {job.outputFilename}
        </span>
      </div>
    </div>
  );
}
