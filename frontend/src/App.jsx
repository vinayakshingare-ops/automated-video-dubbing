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
  const [submitError, setSubmitError] = useState("");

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
  }, []);

  useEffect(() => {
    if (!activeJob?.id) return;
    if (activeJob.status === "completed" || activeJob.status === "failed") return;

    const evtSource = new EventSource(`/api/jobs/${activeJob.id}/events`);
    evtSource.onmessage = (event) => {
      try {
        const updated = JSON.parse(event.data);
        setActiveJob(updated);
        if (updated.status === "completed" || updated.status === "failed") {
          evtSource.close();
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
        form.append("ttsEngine", payload.ttsEngine || "edge");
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
    } catch (err) {
      setSubmitError(`Network error: ${err.message}`);
    }
  };

  const isRunning = activeJob?.status === "queued" || activeJob?.status === "processing";

  return (
    <main className="container">
      <header className="header">
        <h1>Automated Video Dubbing Studio</h1>
        <p>YouTube URL → Whisper Transcription → Dynamic Translation → Edge-TTS → Time-Aligned MP4</p>
        {gpuInfo && (
          <p style={{ marginTop: "0.5rem", fontSize: "0.85rem", color: gpuInfo.available ? "#4ade80" : "#94a3b8" }}>
            {gpuInfo.available
              ? `GPU Connected: ${gpuInfo.name} (${gpuInfo.vramTotalMb} MB VRAM · CUDA)`
              : "Compute: CPU Mode"}
          </p>
        )}
      </header>

      <JobForm languages={languages} gpuAvailable={Boolean(gpuInfo?.available)} onSubmit={handleStartJob} disabled={isRunning} />

      {submitError && <div className="error-banner">{submitError}</div>}

      <ProgressTracker job={activeJob} />
      <VideoResult job={activeJob} />
    </main>
  );
}
