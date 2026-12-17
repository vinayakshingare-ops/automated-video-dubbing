"""
Lightweight Cloud GPU server for k2-fsa/OmniVoice (run on Google Colab T4 / RunPod).

Quickstart on Google Colab / Cloud GPU (8GB+ VRAM):
    pip install omnivoice fastapi uvicorn soundfile
    python omnivoice_server.py
    # Then expose port 8001 with cloudflared/ngrok and paste URL into http://localhost:5173
"""

import io
import os
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
import soundfile as sf
import torch
from omnivoice import OmniVoice

app = FastAPI(title="OmniVoice Cloud GPU TTS Server")
_device = "cuda:0" if torch.cuda.is_available() else "cpu"
_model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=_device)


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "en"
    voice: str = "warm expressive male narrator"
    rate: str = "+0%"


@app.get("/health")
def health():
    return {"status": "ok", "device": _device, "model": "k2-fsa/OmniVoice"}


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    instruct = f"Natural, expressive, human-like {req.voice} speaking clearly."
    audio_arr, sr = _model.generate_voice_design(
        text=req.text,
        language=req.language,
        instruct=instruct,
    )
    buf = io.BytesIO()
    sf.write(buf, audio_arr, sr, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)
