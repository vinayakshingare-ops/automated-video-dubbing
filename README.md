# Automated Video Dubbing System

A full-stack automated video dubbing pipeline that downloads a YouTube video in any language, transcribes speech with timestamps, translates into a user-selected target language, synthesizes natural-sounding speech, time-aligns each dubbed line to the original timestamps, and merges the new audio track into the final MP4 video.

## Architecture

```
automated-video-dubbing/
├── python/                  # Modular Python dubbing engine
│   ├── main.py              # CLI with interactive terminal prompt for URL & target language
│   ├── requirements.txt
│   └── dubber/
│       ├── config.py        # Language presets, aliases & Edge-TTS neural voices
│       ├── downloader.py    # yt-dlp YouTube downloader
│       ├── transcriber.py   # FFmpeg 16kHz WAV extraction + Whisper timestamped transcription
│       ├── translator.py    # Dynamic target-language translation (deep-translator)
│       ├── synthesizer.py   # Edge-TTS neural voice synthesis (with gTTS fallback)
│       ├── mixer.py         # FFmpeg atempo timing alignment + MoviePy audio/video muxing
│       └── pipeline.py      # End-to-end orchestration & progress reporting
├── backend/                 # Node.js + Express API server
│   ├── package.json
│   ├── .env.example
│   └── src/
│       ├── index.js         # Express entry point
│       ├── routes/jobs.js   # REST + SSE endpoints (/api/jobs, /events, /video)
│       └── services/jobManager.js  # Child-process runner & progress parser
└── frontend/                # React + Vite studio UI
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        └── components/
            ├── JobForm.jsx
            ├── ProgressTracker.jsx
            └── VideoResult.jsx
```

## Prerequisites

- **Python** 3.10+
- **Node.js** 18+ and **npm**
- **FFmpeg** installed and available on system `PATH`

## Setup Instructions

### 1. Python Dubbing Engine

```bash
cd automated-video-dubbing/python
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

#### Running the Python CLI Directly (Interactive Terminal Prompt)

When run without `--target-lang`, the script prompts you in the terminal to specify the target language before translation:

```bash
python main.py
```

Or pass the YouTube URL directly and still be prompted for the target language:

```bash
python main.py --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

Non-interactive example (for automation):

```bash
python main.py --url "https://www.youtube.com/watch?v=..." --target-lang en --whisper-model base
```

### 2. Node.js Backend

```bash
cd automated-video-dubbing/backend
npm install
cp .env.example .env
# If using a Python virtualenv, set PYTHON_BIN in .env to its python executable path
npm run dev
```

The backend runs on `http://localhost:5000`.

### 3. React Frontend

```bash
cd automated-video-dubbing/frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## API Endpoints

- `GET /api/health` — Health check
- `GET /api/languages` — List supported preset target languages
- `POST /api/jobs` — Start a dubbing job (`{ url, targetLang, whisperModel, useGtts }`)
- `GET /api/jobs/:id` — Poll job status & logs
- `GET /api/jobs/:id/events` — Server-Sent Events (SSE) stream of real-time progress
- `GET /api/jobs/:id/video` — Stream MP4 (`?download=1` triggers file download)
