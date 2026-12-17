import { spawn } from "node:child_process";
import EventEmitter from "node:events";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { v4 as uuidv4 } from "uuid";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PYTHON_SCRIPT = path.resolve(__dirname, "../../../python/main.py");
const DEFAULT_OUTPUT_DIR = path.resolve(__dirname, "../../../output");

export const SUPPORTED_LANGUAGES = [
  { code: "en", name: "English" },
  { code: "es", name: "Spanish" },
  { code: "fr", name: "French" },
  { code: "de", name: "German" },
  { code: "hi", name: "Hindi" },
  { code: "ja", name: "Japanese" },
  { code: "ko", name: "Korean" },
  { code: "pt", name: "Portuguese" },
  { code: "it", name: "Italian" },
  { code: "zh-cn", name: "Chinese (Simplified)" },
  { code: "ar", name: "Arabic" },
  { code: "ru", name: "Russian" },
];

class JobManager extends EventEmitter {
  constructor() {
    super();
    this.jobs = new Map();
  }

  createJob({ url = "", videoFile = "", targetLang = "en", whisperModel = "small", device = "auto", ttsEngine = "edge", ttsRate = "+5%", ttsPitch = "+1Hz", omnivoiceUrl = "", cookiesFromBrowser = "", preserveBgMusic = false, useGtts = false, voice = "" }) {
    const id = uuidv4();
    const outputDir = path.resolve(process.env.OUTPUT_DIR || DEFAULT_OUTPUT_DIR, id);
    fs.mkdirSync(outputDir, { recursive: true });

    const job = {
      id,
      url,
      videoFile,
      targetLang,
      whisperModel,
      device,
      ttsEngine,
      omnivoiceUrl,
      cookiesFromBrowser,
      preserveBgMusic,
      status: "queued",
      step: "queued",
      percent: 0,
      message: "Job queued",
      logs: [],
      outputPath: null,
      outputFilename: null,
      error: null,
      createdAt: new Date().toISOString(),
    };

    this.jobs.set(id, job);
    this.#spawnPythonWorker(job, outputDir, { useGtts, voice, ttsEngine, ttsRate, ttsPitch, omnivoiceUrl, preserveBgMusic, videoFile, cookiesFromBrowser });
    return job;
  }

  getJob(id) {
    return this.jobs.get(id) || null;
  }

  listJobs() {
    return Array.from(this.jobs.values()).sort(
      (a, b) => new Date(b.createdAt) - new Date(a.createdAt)
    );
  }

  #spawnPythonWorker(job, outputDir, { useGtts, voice, ttsEngine, ttsRate, ttsPitch, omnivoiceUrl, preserveBgMusic, videoFile, cookiesFromBrowser }) {
    const pythonBin = process.env.PYTHON_BIN || "python";
    const args = [PYTHON_SCRIPT];

    if (videoFile) {
      args.push("--video-file", videoFile);
    } else {
      args.push("--url", job.url);
    }

    args.push(
      "--target-lang",
      job.targetLang,
      "--whisper-model",
      job.whisperModel,
      "--device",
      job.device || "auto",
      "--tts-engine",
      ttsEngine || "edge",
      "--tts-rate",
      ttsRate || "+5%",
      "--tts-pitch",
      ttsPitch || "+1Hz",
      "--output-dir",
      outputDir,
      "--non-interactive",
      "--json-events"
    );

    if (useGtts) args.push("--gtts");
    if (voice) args.push("--voice", voice);
    if (omnivoiceUrl) args.push("--omnivoice-url", omnivoiceUrl);
    if (preserveBgMusic) args.push("--preserve-bg-music");
    if (cookiesFromBrowser) args.push("--cookies-from-browser", cookiesFromBrowser);
    if (job.targetLang.toLowerCase() === "en") args.push("--whisper-translate");

    job.status = "processing";
    this.#notify(job);

    const child = spawn(pythonBin, args, {
      cwd: path.dirname(PYTHON_SCRIPT),
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });

    let stdoutBuffer = "";

    child.stdout.on("data", (chunk) => {
      stdoutBuffer += chunk.toString();
      const lines = stdoutBuffer.split(/\r?\n/);
      stdoutBuffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;
        if (line.startsWith("PROGRESS::")) {
          try {
            const evt = JSON.parse(line.slice("PROGRESS::".length));
            job.step = evt.step;
            job.percent = evt.percent;
            job.message = evt.message;
          } catch {
            // Ignore malformed progress JSON
          }
        } else {
          job.logs.push(line);
          if (job.logs.length > 200) job.logs.shift();
        }
        this.#notify(job);
      }
    });

    child.stderr.on("data", (chunk) => {
      const text = chunk.toString().trim();
      if (text) {
        job.logs.push(`[stderr] ${text}`);
        if (job.logs.length > 200) job.logs.shift();
        this.#notify(job);
      }
    });

    child.on("close", (code) => {
      if (code === 0) {
        const files = fs.readdirSync(outputDir).filter((f) => f.endsWith(".mp4"));
        if (files.length > 0) {
          job.outputFilename = files[0];
          job.outputPath = path.join(outputDir, files[0]);
          job.status = "completed";
          job.step = "done";
          job.percent = 100;
          job.message = "Dubbing completed successfully";
        } else {
          job.status = "failed";
          job.error = "Python pipeline exited cleanly but no MP4 file was found.";
        }
      } else {
        job.status = "failed";
        job.error = `Dubbing process exited with code ${code}`;
      }
      this.#notify(job);
    });

    child.on("error", (err) => {
      job.status = "failed";
      job.error = `Failed to start Python worker: ${err.message}`;
      this.#notify(job);
    });
  }

  #notify(job) {
    this.emit(`job:${job.id}`, { ...job });
  }
}

export const jobManager = new JobManager();
