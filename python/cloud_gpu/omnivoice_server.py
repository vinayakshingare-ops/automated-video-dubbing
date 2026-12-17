"""
Lightweight Cloud GPU server for k2-fsa/OmniVoice (run on Google Colab T4 / RunPod).

Quickstart on Google Colab / Cloud GPU (8GB+ VRAM):
    pip install omnivoice fastapi uvicorn soundfile
    python omnivoice_server.py
    # Then expose port 8001 with cloudflared/ngrok and paste URL into http://localhost:5173
"""

import io
import os
import threading
import traceback
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
import soundfile as sf
import torch
from omnivoice import OmniVoice

app = FastAPI(title="OmniVoice Cloud GPU TTS Server")
_device = "cuda:0" if torch.cuda.is_available() else "cpu"
_dtype = torch.float16 if _device.startswith("cuda") else torch.float32
_model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=_device, dtype=_dtype)
_gpu_lock = threading.Lock()
_req_count = 0

_VOICE_INSTRUCT_MAP = {
    "en-US-AndrewMultilingualNeural": "male, young adult, moderate pitch, american accent",
    "en-US-AndrewNeural": "male, young adult, moderate pitch, american accent",
    "en-US-GuyNeural": "male, middle-aged, low pitch, american accent",
    "en-IN-PrabhatNeural": "male, young adult, moderate pitch, indian accent",
    "en-IN-NeerjaNeural": "female, young adult, moderate pitch, indian accent",
    "en-US-JennyNeural": "female, young adult, moderate pitch, american accent",
    "en-US-AriaNeural": "female, young adult, moderate pitch, american accent",
    "am_michael": "male, young adult, moderate pitch, american accent",
    "am_adam": "male, middle-aged, low pitch, american accent",
    "af_heart": "female, young adult, moderate pitch, american accent",
    "af_bella": "female, young adult, moderate pitch, american accent",
}

_VALID_INSTRUCT_TOKENS = {
    "male", "female", "child", "teenager", "young adult", "middle-aged", "elderly",
    "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch",
    "whisper", "american accent", "british accent", "australian accent",
    "canadian accent", "indian accent", "chinese accent", "korean accent",
    "japanese accent", "portuguese accent", "russian accent",
}


def _resolve_instruct(voice: str) -> str:
    v = (voice or "").strip()
    if v in _VOICE_INSTRUCT_MAP:
        return _VOICE_INSTRUCT_MAP[v]
    parts = [p.strip().lower() for p in v.split(",") if p.strip()]
    if parts and all(p in _VALID_INSTRUCT_TOKENS for p in parts):
        return ", ".join(parts)
    low = v.lower()
    if any(k in low for k in ("female", "neerja", "jenny", "aria", "af_", "bf_", "swara", "woman")):
        return "female, young adult, moderate pitch, american accent"
    return "male, young adult, moderate pitch, american accent"


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "en"
    voice: str = "male, young adult, moderate pitch, american accent"
    rate: str = "+0%"


@app.get("/health")
def health():
    return {"status": "ok", "device": _device, "model": "k2-fsa/OmniVoice"}


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    global _req_count
    try:
        instruct = _resolve_instruct(req.voice)
        with _gpu_lock:
            with torch.inference_mode():
                audio = _model.generate(
                    text=req.text,
                    instruct=instruct,
                )
            _req_count += 1
            if _device.startswith("cuda") and _req_count % 40 == 0:
                torch.cuda.empty_cache()
        first = audio[0] if isinstance(audio, (list, tuple)) else audio
        if hasattr(first, "detach"):
            wav = first.squeeze(0).detach().cpu().float().numpy()
        else:
            wav = first
        buf = io.BytesIO()
        sf.write(buf, wav, 24000, format="WAV")
        return Response(content=buf.getvalue(), media_type="audio/wav")
    except Exception as exc:
        if _device.startswith("cuda"):
            torch.cuda.empty_cache()
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "traceback": traceback.format_exc()},
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)
