import React, { useState } from "react";

const WHISPER_MODELS = [
  { id: "tiny", label: "Tiny (Fastest)" },
  { id: "base", label: "Base (Balanced)" },
  { id: "small", label: "Small (Better accuracy)" },
  { id: "medium", label: "Medium (High accuracy)" },
];

const DEVICE_OPTIONS = [
  { id: "auto", label: "Auto (NVIDIA GPU if available)" },
  { id: "cuda", label: "NVIDIA CUDA (GPU)" },
  { id: "cpu", label: "CPU (int8)" },
];

export default function JobForm({ languages, onSubmit, disabled }) {
  const [url, setUrl] = useState("");
  const [targetLang, setTargetLang] = useState("en");
  const [whisperModel, setWhisperModel] = useState("base");
  const [device, setDevice] = useState("auto");
  const [voiceCloning, setVoiceCloning] = useState(true);
  const [preserveBgMusic, setPreserveBgMusic] = useState(false);
  const [useGtts, setUseGtts] = useState(false);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!url.trim()) return;
    onSubmit({ url: url.trim(), targetLang, whisperModel, device, voiceCloning, preserveBgMusic, useGtts });
  };

  return (
    <form className="card" onSubmit={handleSubmit}>
      <div className="form-grid">
        <div className="full-width">
          <label htmlFor="yt-url">YouTube Video URL</label>
          <input
            id="yt-url"
            type="url"
            placeholder="https://www.youtube.com/watch?v=..."
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            required
            disabled={disabled}
          />
        </div>

        <div>
          <label htmlFor="target-lang">Target Dubbing Language</label>
          <select
            id="target-lang"
            value={targetLang}
            onChange={(e) => setTargetLang(e.target.value)}
            disabled={disabled}
          >
            {languages.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.name} ({lang.code})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="whisper-model">Whisper Transcription Model</label>
          <select
            id="whisper-model"
            value={whisperModel}
            onChange={(e) => setWhisperModel(e.target.value)}
            disabled={disabled}
          >
            {WHISPER_MODELS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>

        <div className="full-width">
          <label htmlFor="compute-device">Compute Device (GPU / CPU)</label>
          <select
            id="compute-device"
            value={device}
            onChange={(e) => setDevice(e.target.value)}
            disabled={disabled}
          >
            {DEVICE_OPTIONS.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>
        </div>

        <div className="full-width">
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={voiceCloning}
              onChange={(e) => setVoiceCloning(e.target.checked)}
              disabled={disabled}
            />
            Preserve original speaker voice identity (OpenVoice V2 cross-lingual cloning)
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={preserveBgMusic}
              onChange={(e) => setPreserveBgMusic(e.target.checked)}
              disabled={disabled}
            />
            Preserve background ambience (ducked under English speech)
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={useGtts}
              onChange={(e) => setUseGtts(e.target.checked)}
              disabled={disabled}
            />
            Use gTTS fallback instead of Edge-TTS neural voices
          </label>
        </div>

        <div className="full-width">
          <button className="btn" type="submit" disabled={disabled}>
            {disabled ? "Dubbing in Progress..." : "Start Automated Dubbing"}
          </button>
        </div>
      </div>
    </form>
  );
}
