import { execFile } from "node:child_process";
import express from "express";
import fs from "node:fs";
import path from "node:path";
import multer from "multer";
import { jobManager, SUPPORTED_LANGUAGES } from "../services/jobManager.js";

const router = express.Router();
const UPLOAD_DIR = path.resolve(process.env.OUTPUT_DIR || "../output", "uploads");
fs.mkdirSync(UPLOAD_DIR, { recursive: true });
const upload = multer({ dest: UPLOAD_DIR, limits: { fileSize: 2 * 1024 * 1024 * 1024 } });

const YOUTUBE_URL_REGEX = /^(https?:\/\/)?(www\.)?(youtube\.com|youtu\.be)\/.+/i;

router.get("/gpu", (_req, res) => {
  execFile(
    "nvidia-smi",
    ["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
    { timeout: 3000 },
    (err, stdout) => {
      if (err || !stdout.trim()) {
        return res.json({ available: false, name: "CPU only" });
      }
      const [name, total, free] = stdout.trim().split(/\r?\n/)[0].split(",").map((s) => s.trim());
      return res.json({
        available: true,
        name,
        vramTotalMb: Number(total) || 0,
        vramFreeMb: Number(free) || 0,
      });
    }
  );
});

router.get("/languages", (_req, res) => {
  res.json({ languages: SUPPORTED_LANGUAGES });
});

router.get("/jobs", (_req, res) => {
  res.json({ jobs: jobManager.listJobs() });
});

router.post("/jobs", (req, res) => {
  const { url, targetLang = "en", whisperModel = "small", device = "auto", ttsEngine = "edge", ttsRate = "+2%", ttsPitch = "+1Hz", omnivoiceUrl = "", cookiesFromBrowser = "", preserveBgMusic = false, useGtts = false, voice = "" } = req.body || {};

  if (!url || typeof url !== "string" || !YOUTUBE_URL_REGEX.test(url.trim())) {
    return res.status(400).json({ error: "Please provide a valid YouTube URL." });
  }

  const job = jobManager.createJob({
    url: url.trim(),
    targetLang: String(targetLang).trim() || "en",
    whisperModel: String(whisperModel).trim() || "small",
    device: String(device || "auto").trim(),
    ttsEngine: String(ttsEngine || "edge").trim(),
    ttsRate: String(ttsRate || "+2%").trim(),
    ttsPitch: String(ttsPitch || "+1Hz").trim(),
    omnivoiceUrl: String(omnivoiceUrl || "").trim(),
    cookiesFromBrowser: String(cookiesFromBrowser || "").trim(),
    preserveBgMusic: Boolean(preserveBgMusic),
    useGtts: Boolean(useGtts),
    voice: String(voice || "").trim(),
  });

  res.status(202).json({ job });
});

router.post("/jobs/upload", upload.single("video"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "Please select a video file to upload." });
  }
  const { targetLang = "en", whisperModel = "small", device = "auto", ttsEngine = "edge", ttsRate = "+2%", ttsPitch = "+1Hz", omnivoiceUrl = "", preserveBgMusic = "false", useGtts = "false", voice = "" } = req.body || {};
  const ext = path.extname(req.file.originalname) || ".mp4";
  const targetPath = `${req.file.path}${ext}`;
  fs.renameSync(req.file.path, targetPath);

  const job = jobManager.createJob({
    videoFile: targetPath,
    targetLang: String(targetLang).trim() || "en",
    whisperModel: String(whisperModel).trim() || "small",
    device: String(device || "auto").trim(),
    ttsEngine: String(ttsEngine || "edge").trim(),
    ttsRate: String(ttsRate || "+2%").trim(),
    ttsPitch: String(ttsPitch || "+1Hz").trim(),
    omnivoiceUrl: String(omnivoiceUrl || "").trim(),
    preserveBgMusic: preserveBgMusic === "true" || preserveBgMusic === true,
    useGtts: useGtts === "true" || useGtts === true,
    voice: String(voice || "").trim(),
  });

  res.status(202).json({ job });
});

router.get("/jobs/:id", (req, res) => {
  const job = jobManager.getJob(req.params.id);
  if (!job) return res.status(404).json({ error: "Job not found" });
  res.json({ job });
});

router.get("/jobs/:id/events", (req, res) => {
  const job = jobManager.getJob(req.params.id);
  if (!job) return res.status(404).json({ error: "Job not found" });

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders();

  const sendEvent = (data) => {
    res.write(`data: ${JSON.stringify(data)}\n\n`);
  };

  sendEvent(job);

  const listener = (updatedJob) => {
    sendEvent(updatedJob);
    if (updatedJob.status === "completed" || updatedJob.status === "failed") {
      res.end();
    }
  };

  jobManager.on(`job:${job.id}`, listener);
  req.on("close", () => {
    jobManager.off(`job:${job.id}`, listener);
  });
});

router.get("/jobs/:id/video", (req, res) => {
  const job = jobManager.getJob(req.params.id);
  if (!job) return res.status(404).json({ error: "Job not found" });
  if (job.status !== "completed" || !job.outputPath || !fs.existsSync(job.outputPath)) {
    return res.status(409).json({ error: "Dubbed video is not ready yet." });
  }

  if (req.query.download === "1") {
    return res.download(job.outputPath, job.outputFilename || "dubbed_video.mp4");
  }
  return res.sendFile(job.outputPath);
});

export default router;
