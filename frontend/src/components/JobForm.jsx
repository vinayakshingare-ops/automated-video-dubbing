import React, { useState } from "react";

const WHISPER_MODELS = [
  { id: "tiny", label: "Tiny (Fastest)" },
  { id: "base", label: "Base (Balanced)" },
  { id: "small", label: "Small (Better accuracy)" },
  { id: "medium", label: "Medium (High accuracy)" },
];

export default function JobForm({ languages, onSubmit, disabled }) {
  const [url, setUrl] = useState("");
  const [targetLang, setTargetLang] = useState("en");
  const [whisperModel, setWhisperModel] = useState("base");
  const [useGtts, setUseGtts] = useState(false);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!url.trim()) return;
    onSubmit({ url: url.trim(), targetLang, whisperModel, useGtts });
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
