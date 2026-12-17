import React, { useRef, useState } from "react";

const WHISPER_MODELS = [
  { id: "tiny", label: "Tiny (Fastest)" },
  { id: "base", label: "Base (Balanced)" },
  { id: "small", label: "Small (Best for 4GB VRAM)" },
  { id: "medium", label: "Medium (High accuracy)" },
];

const DEVICE_OPTIONS = [
  { id: "auto", label: "Auto (NVIDIA GPU if available)" },
  { id: "cuda", label: "NVIDIA CUDA (GPU)" },
  { id: "cpu", label: "CPU (int8)" },
];

const TTS_ENGINE_OPTIONS = [
  { id: "kokoro", label: "Kokoro-ONNX (82M Humanized · Offline)" },
  { id: "edge", label: "Edge-TTS (Expressive Neural · Online)" },
  { id: "omnivoice", label: "OmniVoice (Cloud GPU Bridge)" },
];

const VOICE_OPTIONS = [
  { id: "am_michael", label: "Michael (Kokoro Warm Male · Default)" },
  { id: "am_fenrir", label: "Fenrir (Kokoro Deep Male)" },
  { id: "bm_george", label: "George (Kokoro British Male)" },
  { id: "af_heart", label: "Heart (Kokoro Warm Female)" },
  { id: "en-US-AndrewMultilingualNeural", label: "Andrew Multilingual (Edge Male)" },
  { id: "en-IN-PrabhatNeural", label: "Prabhat (Edge Indian English Male)" },
  { id: "en-IN-NeerjaNeural", label: "Neerja (Edge Indian English Female)" },
  { id: "", label: "Auto (Engine Default)" },
];

const BROWSER_COOKIE_OPTIONS = [
  { id: "", label: "None (Default)" },
  { id: "chrome", label: "Google Chrome" },
  { id: "edge", label: "Microsoft Edge" },
  { id: "brave", label: "Brave" },
  { id: "firefox", label: "Firefox" },
];

export default function JobForm({ languages, gpuAvailable = true, onSubmit, disabled }) {
  const [sourceMode, setSourceMode] = useState("file");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [targetLang, setTargetLang] = useState("en");
  const [whisperModel, setWhisperModel] = useState("small");
  const [ttsEngine, setTtsEngine] = useState("kokoro");
  const [omnivoiceUrl, setOmnivoiceUrl] = useState("");
  const [voice, setVoice] = useState("am_michael");
  const [device, setDevice] = useState(gpuAvailable ? "cuda" : "auto");
  const [cookiesFromBrowser, setCookiesFromBrowser] = useState("");
  const [preserveBgMusic, setPreserveBgMusic] = useState(false);
  const [useGtts, setUseGtts] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const fileInputRef = useRef(null);

  const handleFilePick = (picked) => {
    if (picked) setFile(picked);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (sourceMode === "file") {
      if (!file) return;
      onSubmit({ file, targetLang, whisperModel, ttsEngine, omnivoiceUrl, voice, device, preserveBgMusic, useGtts });
      return;
    }
    if (!url.trim()) return;
    onSubmit({
      url: url.trim(),
      targetLang,
      whisperModel,
      ttsEngine,
      omnivoiceUrl,
      voice,
      device,
      cookiesFromBrowser,
      preserveBgMusic,
      useGtts,
    });
  };

  return (
    <form className="card" onSubmit={handleSubmit}>
      <div className="form-hero">
        <div className="form-hero-title">
          <span>🎬</span>
          <span>Translate Your Video</span>
        </div>
        <p>
          Dub Hindi &amp; multilingual videos into natural English with speaker-matched voices and precise timestamp sync.
        </p>
      </div>

      <div className="form-body">
        <div className="seg-tabs">
          <button
            type="button"
            className={`seg-tab ${sourceMode === "file" ? "active" : ""}`}
            onClick={() => setSourceMode("file")}
            disabled={disabled}
          >
            Upload a File
          </button>
          <button
            type="button"
            className={`seg-tab ${sourceMode === "url" ? "active" : ""}`}
            onClick={() => setSourceMode("url")}
            disabled={disabled}
          >
            YouTube URL
          </button>
        </div>

        {sourceMode === "file" ? (
          <div
            className={`dropzone ${dragOver ? "dragover" : ""}`}
            onClick={() => !disabled && fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              if (!disabled && e.dataTransfer.files?.[0]) {
                handleFilePick(e.dataTransfer.files[0]);
              }
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              style={{ display: "none" }}
              onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
              disabled={disabled}
            />
            <div className="dropzone-icon">📹</div>
            <div className="dropzone-title">
              {file ? file.name : "Drop to Upload"}
            </div>
            <div className="dropzone-hint">
              {file
                ? `${(file.size / (1024 * 1024)).toFixed(1)} MB ready`
                : "Upload formats: MP4, MOV, WEBM (Up to 2 GB)"}
            </div>
          </div>
        ) : (
          <div>
            <label className="field-label" htmlFor="youtube-url">YouTube Video URL</label>
            <input
              id="youtube-url"
              type="url"
              required={sourceMode === "url"}
              placeholder="https://www.youtube.com/watch?v=..."
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              disabled={disabled}
            />
          </div>
        )}

        <div>
          <label className="field-label" htmlFor="target-lang">Target Dubbing Language</label>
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
          <label className="field-label" htmlFor="tts-engine">TTS Voice Engine</label>
          <select
            id="tts-engine"
            value={ttsEngine}
            onChange={(e) => setTtsEngine(e.target.value)}
            disabled={disabled}
          >
            {TTS_ENGINE_OPTIONS.map((eng) => (
              <option key={eng.id} value={eng.id}>
                {eng.label}
              </option>
            ))}
          </select>
        </div>

        {ttsEngine === "omnivoice" && (
          <div>
            <label className="field-label" htmlFor="omnivoice-url">OmniVoice Cloud GPU URL</label>
            <input
              id="omnivoice-url"
              type="url"
              placeholder="https://xxxx.trycloudflare.com"
              value={omnivoiceUrl}
              onChange={(e) => setOmnivoiceUrl(e.target.value)}
              disabled={disabled}
            />
          </div>
        )}

        <label className="toggle-row">
          <span>Preserve background ambience</span>
          <span className="switch">
            <input
              type="checkbox"
              checked={preserveBgMusic}
              onChange={(e) => setPreserveBgMusic(e.target.checked)}
              disabled={disabled}
            />
            <span className="slider" />
          </span>
        </label>

        <label className="toggle-row">
          <span>Use gTTS fallback instead of neural voices</span>
          <span className="switch">
            <input
              type="checkbox"
              checked={useGtts}
              onChange={(e) => setUseGtts(e.target.checked)}
              disabled={disabled}
            />
            <span className="slider" />
          </span>
        </label>

        <button
          type="button"
          className="advanced-toggle"
          onClick={() => setShowAdvanced((v) => !v)}
        >
          {showAdvanced ? "▾ Hide Advanced Model & GPU Settings" : "▸ Advanced Model, Voice & GPU Settings"}
        </button>

        {showAdvanced && (
          <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem", paddingTop: "0.25rem" }}>
            <div className="two-col">
              <div>
                <label className="field-label" htmlFor="whisper-model">Whisper Model</label>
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
              <div>
                <label className="field-label" htmlFor="compute-device">Compute Device</label>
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
            </div>

            <div>
              <label className="field-label" htmlFor="voice-select">Primary Voice Preset</label>
              <select
                id="voice-select"
                value={voice}
                onChange={(e) => setVoice(e.target.value)}
                disabled={disabled}
              >
                {VOICE_OPTIONS.map((v) => (
                  <option key={v.id || "auto"} value={v.id}>
                    {v.label}
                  </option>
                ))}
              </select>
            </div>

            {sourceMode === "url" && (
              <div>
                <label className="field-label" htmlFor="cookies-browser">YouTube Browser Cookies (If Bot Check)</label>
                <select
                  id="cookies-browser"
                  value={cookiesFromBrowser}
                  onChange={(e) => setCookiesFromBrowser(e.target.value)}
                  disabled={disabled}
                >
                  {BROWSER_COOKIE_OPTIONS.map((b) => (
                    <option key={b.id || "none"} value={b.id}>
                      {b.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
        )}

        <button
          className="btn-cta"
          type="submit"
          disabled={disabled || (sourceMode === "file" ? !file : !url.trim())}
        >
          {disabled ? "Dubbing in Progress..." : "Translate this video! →"}
        </button>
      </div>
    </form>
  );
}
