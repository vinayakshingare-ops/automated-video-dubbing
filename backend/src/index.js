import cors from "cors";
import dotenv from "dotenv";
import express from "express";
import jobsRouter from "./routes/jobs.js";

dotenv.config();

const app = express();
const PORT = Number(process.env.PORT || 5000);
const CORS_ORIGIN = process.env.CORS_ORIGIN || "http://localhost:5173";

app.use(cors({ origin: CORS_ORIGIN }));
app.use(express.json());

app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", service: "automated-video-dubbing-backend" });
});

app.use("/api", jobsRouter);

app.listen(PORT, () => {
  console.log(`Dubbing backend listening on http://localhost:${PORT}`);
});
