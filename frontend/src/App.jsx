import React, { useEffect, useState } from "react";
import JobForm from "./components/JobForm.jsx";
import ProgressTracker from "./components/ProgressTracker.jsx";
import VideoResult from "./components/VideoResult.jsx";

const FALLBACK_LANGUAGES = [
  { code: "en", name: "English" },
  { code: "es", name: "Spanish" },
  { code: "fr", name: "French" },
  { code: "de", name: "German" },
  { code: "hi", name: "Hindi" },
  { code: "ja", name: "Japanese" },
];

export default function App() {
  const [languages, setLanguages] = useState(FALLBACK_LANGUAGES);
  const [gpuInfo, setGpuInfo] = useState(null);
  const [activeJob, setActiveJob] = useState(null);
  const [jobsList, setJobsList] = useState([]);
  const [rightTab, setRightTab] = useState("videos");
  const [submitError, setSubmitError] = useState("");

  const refreshJobs = () => {
    fetch("/api/jobs")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (Array.isArray(data?.jobs)) setJobsList(data.jobs);
      })
      .catch(() => {});
  };

  useEffect(() => {
    fetch("/api/languages")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.languages?.length) setLanguages(data.languages);
      })
      .catch(() => {});

    fetch("/api/gpu")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setGpuInfo(data);
      })
      .catch(() => {});

    refreshJobs();
  }, []);

  useEffect(() => {
    if (!activeJob?.id) return;
    if (activeJob.status === "completed" || activeJob.status === "failed") {
      refreshJobs();
      return;
    }

    const evtSource = new EventSource(`/api/jobs/${activeJob.id}/events`);
    evtSource.onmessage = (event) => {
      try {
        const updated = JSON.parse(event.data);
        setActiveJob(updated);
        setJobsList((prev) => {
          const exists = prev.some((j) => j.id === updated.id);
          return exists ? prev.map((j) => (j.id === updated.id ? updated : j)) : [updated, ...prev];
        });
        if (updated.status === "completed" || updated.status === "failed") {
          evtSource.close();
          refreshJobs();
        }
      } catch {
        // Ignore malformed SSE payload
      }
    };

    evtSource.onerror = async () => {
      evtSource.close();
      try {
        const res = await fetch(`/api/jobs/${activeJob.id}`);
        if (res.status === 404) {
          setSubmitError("Backend restarted; previous job session ended. Please start a fresh dub.");
          setActiveJob(null);
        } else if (res.ok) {
          const data = await res.json();
          if (data?.job) setActiveJob(data.job);
        }
      } catch {
        // Ignore network errors
      }
    };

    return () => evtSource.close();
  }, [activeJob?.id, activeJob?.status]);

  const handleStartJob = async (payload) => {
    setSubmitError("");
    try {
      let res;
      if (payload.file) {
        const form = new FormData();
        form.append("video", payload.file);
        form.append("targetLang", payload.targetLang);
        form.append("whisperModel", payload.whisperModel);
        form.append("device", payload.device);
        form.append("ttsEngine", payload.ttsEngine || "kokoro");
        form.append("omnivoiceUrl", payload.omnivoiceUrl || "");
        form.append("voice", payload.voice || "");
        form.append("preserveBgMusic", String(Boolean(payload.preserveBgMusic)));
        form.append("useGtts", String(Boolean(payload.useGtts)));
        res = await fetch("/api/jobs/upload", { method: "POST", body: form });
      } else {
        res = await fetch("/api/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      const data = await res.json();
      if (!res.ok) {
        setSubmitError(data.error || "Failed to start dubbing job.");
        return;
      }
      setActiveJob(data.job);
      setJobsList((prev) => [data.job, ...prev.filter((j) => j.id !== data.job.id)]);
      setRightTab("pipeline");
    } catch (err) {
      setSubmitError(`Network error: ${err.message}`);
    }
  };

  const isRunning = activeJob?.status === "queued" || activeJob?.status === "processing";

  return (
    <>
      <nav className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-mark">▶</span>
            <span>dubstudio</span>
          </div>
          <div className="topbar-meta">
            {gpuInfo && (
              <span className={`status-pill ${gpuInfo.available ? "gpu-on" : ""}`}>
                {gpuInfo.available
                  ? `${gpuInfo.name} · ${gpuInfo.vramTotalMb} MB CUDA`
                  : "CPU Mode"}
              </span>
            )}
            <span className="status-pill engine">Kokoro-ONNX 82M</span>
          </div>
        </div>
      </nav>

      <main className="workspace">
        <div>
          <JobForm
            languages={languages}
            gpuAvailable={Boolean(gpuInfo?.available)}
            onSubmit={handleStartJob}
            disabled={isRunning}
          />
          {submitError && (
            <div className="error-banner" style={{ marginTop: "1rem" }}>
              {submitError}
            </div>
          )}
        </div>

        <section className="card">
          <div className="panel-tabs">
            <button
              type="button"
              className={`panel-tab ${rightTab === "videos" ? "active" : ""}`}
              onClick={() => setRightTab("videos")}
            >
              🗂 All Videos ({jobsList.length})
            </button>
            <button
              type="button"
              className={`panel-tab ${rightTab === "pipeline" ? "active" : ""}`}
              onClick={() => setRightTab("pipeline")}
            >
              ⚡ Live Pipeline {isRunning ? `(${activeJob?.progress || 0}%)` : ""}
            </button>
          </div>

          {rightTab === "videos" ? (
            jobsList.length === 0 ? (
              <div className="empty-state">
                No dubbed videos in this session yet. Upload an MP4 or paste a YouTube link on the left to start!
              </div>
            ) : (
              <div className="videos-grid">
                {jobsList.map((job) => (
                  <article key={job.id} className="video-card">
                    <div className="video-thumb">
                      {job.status === "completed" ? (
                        <video controls preload="metadata" src={`/api/jobs/${job.id}/video`} />
                      ) : (
                        <div style={{ color: "#94a3b8", fontSize: "0.85rem", fontWeight: 600 }}>
                          {job.status === "failed" ? "Failed" : `${job.stage || "Processing"}...`}
                        </div>
                      )}
                      <span className="thumb-badge">HI → {(job.targetLang || "en").toUpperCase()}</span>
                    </div>
                    <div className="video-card-body">
                      <div className="video-card-meta">
                        <span>{job.ttsEngine || "kokoro"}</span>
                        <span>{job.status}</span>
                      </div>
                      <div className="video-card-title" title={job.outputFilename || job.url || job.id}>
                        {job.outputFilename || job.url || `Job ${job.id.slice(0, 8)}`}
                      </div>
                      {job.status === "processing" || job.status === "queued" ? (
                        <>
                          <div className="progress-bar-track" style={{ margin: "0.25rem 0" }}>
                            <div className="progress-bar-fill" style={{ width: `${job.progress || 0}%` }} />
                          </div>
                          <div className="video-card-meta">
                            <span>{job.stage || "starting"}</span>
                            <span>{job.progress || 0}%</span>
                          </div>
                        </>
                      ) : job.status === "completed" ? (
                        <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.25rem" }}>
                          <a
                            className="btn-outline"
                            href={`/api/jobs/${job.id}/video?download=1`}
                            download={job.outputFilename || "dubbed_video.mp4"}
                          >
                            ⬇ Download
                          </a>
                          <button
                            type="button"
                            className="btn-outline"
                            onClick={() => {
                              setActiveJob(job);
                              setRightTab("pipeline");
                            }}
                          >
                            Logs
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="btn-outline"
                          onClick={() => {
                            setActiveJob(job);
                            setRightTab("pipeline");
                          }}
                        >
                          View Error
                        </button>
                      )}
                    </div>
                  </article>
                ))}
              </div>
            )
          ) : (
            <>
              <ProgressTracker job={activeJob} />
              <VideoResult job={activeJob} />
            </>
          )}
        </section>
      </main>
    </>
  );
}
