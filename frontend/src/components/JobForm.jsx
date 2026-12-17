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

const TTS_ENGINE_OPTIONS = [
  { id: "kokoro", label: "Kokoro-ONNX (82M Studio Humanized · Offline Default)" },
  { id: "edge", label: "Edge-TTS (Expressive Neural · Online)" },
  { id: "omnivoice", label: "OmniVoice (Cloud GPU Bridge · 8GB+ VRAM)" },
];

const VOICE_OPTIONS = [
  { id: "am_michael", label: "Michael (Kokoro Studio Male · Natural Default)" },
  { id: "am_fenrir", label: "Fenrir (Kokoro Deep Male)" },
  { id: "bm_george", label: "George (Kokoro British Male)" },
  { id: "af_heart", label: "Heart (Kokoro Warm Female)" },
  { id: "en-US-AndrewMultilingualNeural", label: "Andrew Multilingual (Edge-TTS Male)" },
  { id: "en-IN-PrabhatNeural", label: "Prabhat (Edge-TTS Indian English Male)" },
  { id: "en-IN-NeerjaNeural", label: "Neerja (Edge-TTS Indian English Female)" },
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
  const [sourceMode, setSourceMode] = useState("url");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState(null);
  const [targetLang, setTargetLang] = useState("en");
  const [whisperModel, setWhisperModel] = useState("small");
  const [ttsEngine, setTtsEngine] = useState("kokoro");
  const [omnivoiceUrl, setOmnivoiceUrl] = useState("");
  const [voice, setVoice] = useState("am_michael");
  const [device, setDevice] = useState(gpuAvailable ? "cuda" : "auto");
  const [cookiesFromBrowser, setCookiesFromBrowser] = useState("");
  const [preserveBgMusic, setPreserveBgMusic] = useState(false);
  const [useGtts, setUseGtts] = useState(false);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (sourceMode === "file") {
      if (!file) return;
      onSubmit({ file, targetLang, whisperModel, ttsEngine, omnivoiceUrl, voice, device, preserveBgMusic, useGtts });
      return;
    }
    if (!url.trim()) return;
    onSubmit({ url: url.trim(), targetLang, whisperModel, ttsEngine, omnivoiceUrl, voice, device, cookiesFromBrowser, preserveBgMusic, useGtts });
  };

  return (
    <form className="card" onSubmit={handleSubmit}>
      <div className="form-grid">
        <div className="full-width" style={{ display: "flex", gap: "0.75rem" }}>
          <button
            type="button"
            className={`btn ${sourceMode === "url" ? "" : "btn-secondary"}`}
            onClick={() => setSourceMode("url")}
            disabled={disabled}
          >
            YouTube URL
          </button>
          <button
            type="button"
            className={`btn ${sourceMode === "file" ? "" : "btn-secondary"}`}
            onClick={() => setSourceMode("file")}
            disabled={disabled}
          >
            Upload Local Video (.mp4)
          </button>
        </div>

        {sourceMode === "url" ? (
          <>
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

            <div className="full-width">
              <label htmlFor="cookies-browser">YouTube Browser Cookies (if YouTube asks to sign in — close that browser first)</label>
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
          </>
        ) : (
          <div className="full-width">
            <label htmlFor="local-video">Select Local Video File (.mp4, .mkv, .webm)</label>
            <input
              id="local-video"
              type="file"
              accept="video/*"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              required
              disabled={disabled}
            />
          </div>
        )}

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

        <div>
          <label htmlFor="tts-engine">TTS Voice Engine</label>
          <select
            id="tts-engine"
            value={ttsEngine}
            onChange={(e) => setTtsEngine(e.target.value)}
            disabled={disabled}
          >
            {TTS_ENGINE_OPTIONS.map((t) => (
              <option key={t.id} value={t.id}>
                {t.label}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="narrator-voice">Narrator Voice</label>
          <select
            id="narrator-voice"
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

        {ttsEngine === "omnivoice" && (
          <div className="full-width">
            <label htmlFor="omnivoice-url">OmniVoice Cloud GPU URL (from Google Colab / RunPod running cloud_gpu/omnivoice_server.py)</label>
            <input
              id="omnivoice-url"
              type="url"
              placeholder="https://xxxx.trycloudflare.com (or leave blank if OMNIVOICE_CLOUD_URL is in backend/.env)"
              value={omnivoiceUrl}
              onChange={(e) => setOmnivoiceUrl(e.target.value)}
              disabled={disabled}
            />
          </div>
        )}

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
