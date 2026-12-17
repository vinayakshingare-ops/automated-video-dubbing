import React from "react";

export default function VideoResult({ job }) {
  if (!job || job.status !== "completed") return null;

  const streamUrl = `/api/jobs/${job.id}/video`;
  const downloadUrl = `/api/jobs/${job.id}/video?download=1`;

  return (
    <div className="card">
      <h2 style={{ marginTop: 0, fontSize: "1.2rem" }}>Dubbed Video Ready</h2>
      <video controls src={streamUrl} />
      <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
        <a className="btn" href={downloadUrl} download={job.outputFilename || "dubbed_video.mp4"}>
          Download MP4
        </a>
        <span style={{ color: "#94a3b8", alignSelf: "center", fontSize: "0.85rem" }}>
          File: {job.outputFilename}
        </span>
      </div>
    </div>
  );
}
