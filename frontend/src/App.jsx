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
  const [activeJob, setActiveJob] = useState(null);
  const [submitError, setSubmitError] = useState("");

  useEffect(() => {
    fetch("/api/languages")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.languages?.length) setLanguages(data.languages);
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
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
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
      </header>

      <JobForm languages={languages} onSubmit={handleStartJob} disabled={isRunning} />

      {submitError && <div className="error-banner">{submitError}</div>}

      <ProgressTracker job={activeJob} />
      <VideoResult job={activeJob} />
    </main>
  );
}
