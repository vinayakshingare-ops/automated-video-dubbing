"""Pluggable TTS engine abstraction and registry for scalable speech synthesis."""

from abc import ABC, abstractmethod
import asyncio
import os
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Type
import urllib.request
import edge_tts
from gtts import gTTS
from .config import LanguageConfig


class TTSEngine(ABC):
    """Abstract base class for pluggable Text-to-Speech backends."""

    name: str = "base"

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        lang_config: LanguageConfig,
        out_path: Path,
        voice_override: Optional[str] = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        retries: int = 3,
    ) -> None:
        """Synthesize `text` to an audio file at `out_path`."""


class EdgeTTSEngine(TTSEngine):
    """Microsoft Edge Neural TTS engine with rate/pitch control and retries."""

    name = "edge"

    async def synthesize(
        self,
        text: str,
        lang_config: LanguageConfig,
        out_path: Path,
        voice_override: Optional[str] = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        retries: int = 3,
    ) -> None:
        voice = voice_override or lang_config.default_voice
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                communicate = edge_tts.Communicate(
                    text=text, voice=voice, rate=rate, pitch=pitch
                )
                await communicate.save(str(out_path))
                if out_path.exists() and out_path.stat().st_size > 0:
                    return
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(0.5 * (2 ** attempt))
        if last_err:
            raise last_err


class GTTSEngine(TTSEngine):
    """Google Text-to-Speech engine wrapped for async concurrency with retries."""

    name = "gtts"

    @staticmethod
    def _save_sync(text: str, lang_code: str, out_path: Path, retries: int) -> None:
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                tts = gTTS(text=text, lang=lang_code, slow=False)
                tts.save(str(out_path))
                if out_path.exists() and out_path.stat().st_size > 0:
                    return
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (2 ** attempt))
        if last_err:
            raise last_err

    async def synthesize(
        self,
        text: str,
        lang_config: LanguageConfig,
        out_path: Path,
        voice_override: Optional[str] = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        retries: int = 3,
    ) -> None:
        await asyncio.to_thread(
            self._save_sync, text, lang_config.gtts_lang, out_path, retries
        )


class KokoroTTSEngine(TTSEngine):
    """Offline humanized neural TTS via thewh1teagle/kokoro-onnx (82M ONNX model)."""

    name = "kokoro"
    _lock = threading.Lock()
    _instance = None
    _voice_cache: Dict[str, object] = {}

    _VOICE_BLENDS = {
        "en-US-AndrewMultilingualNeural": (("am_michael", 0.65), ("am_fenrir", 0.35)),
        "en-US-AndrewNeural": (("am_michael", 0.65), ("am_fenrir", 0.35)),
        "en-IN-PrabhatNeural": (("am_michael", 0.65), ("am_fenrir", 0.35)),
        "en-US-GuyNeural": (("am_adam", 0.60), ("am_eric", 0.40)),
        "en-US-ChristopherNeural": (("am_liam", 0.60), ("am_echo", 0.40)),
        "en-IN-NeerjaNeural": (("af_heart", 0.65), ("af_bella", 0.35)),
        "en-US-JennyNeural": (("af_heart", 0.65), ("af_bella", 0.35)),
        "en-US-AriaNeural": (("af_nova", 0.60), ("af_sarah", 0.40)),
    }

    @classmethod
    def _get_kokoro(cls):
        with cls._lock:
            if cls._instance is None:
                import sys
                import onnxruntime as ort  # type: ignore

                site_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
                if site_nvidia.exists():
                    bin_dirs = [str(p) for p in site_nvidia.glob("*/bin") if p.is_dir()]
                    if bin_dirs:
                        os.environ["PATH"] = os.pathsep.join(bin_dirs) + os.pathsep + os.environ.get("PATH", "")
                        if hasattr(os, "add_dll_directory"):
                            for b in bin_dirs:
                                try:
                                    os.add_dll_directory(b)
                                except OSError:
                                    pass
                if hasattr(ort, "preload_dlls"):
                    try:
                        ort.preload_dlls()
                    except Exception:
                        pass
                if "CUDAExecutionProvider" in ort.get_available_providers() and not os.environ.get("ONNX_PROVIDER"):
                    os.environ["ONNX_PROVIDER"] = "CUDAExecutionProvider"

                from kokoro_onnx import Kokoro  # type: ignore

                cache_dir = Path.home() / ".cache" / "kokoro-onnx"
                cache_dir.mkdir(parents=True, exist_ok=True)
                model_path = cache_dir / "kokoro-v1.0.onnx"
                voices_path = cache_dir / "voices-v1.0.bin"

                base_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
                for fname, dst in [("kokoro-v1.0.onnx", model_path), ("voices-v1.0.bin", voices_path)]:
                    if not dst.exists() or dst.stat().st_size == 0:
                        import requests

                        tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
                        with requests.get(f"{base_url}/{fname}", stream=True, timeout=60) as resp:
                            resp.raise_for_status()
                            with open(tmp_dst, "wb") as fh:
                                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                                    if chunk:
                                        fh.write(chunk)
                        tmp_dst.replace(dst)

                cls._instance = Kokoro(str(model_path), str(voices_path))
            return cls._instance

    @classmethod
    def _resolve_voice_style(cls, kokoro, voice: str):
        v = (voice or "am_michael").strip()
        if v in cls._voice_cache:
            return cls._voice_cache[v]

        if v.startswith(("af_", "am_", "bf_", "bm_")):
            style = kokoro.get_voice_style(v)
        elif v in cls._VOICE_BLENDS:
            (v1, w1), (v2, w2) = cls._VOICE_BLENDS[v]
            style = (w1 * kokoro.get_voice_style(v1)) + (w2 * kokoro.get_voice_style(v2))
        elif any(f in v.lower() for f in ("neerja", "jenny", "aria", "female", "swara")):
            style = (0.65 * kokoro.get_voice_style("af_heart")) + (0.35 * kokoro.get_voice_style("af_bella"))
        else:
            style = (0.65 * kokoro.get_voice_style("am_michael")) + (0.35 * kokoro.get_voice_style("am_fenrir"))

        cls._voice_cache[v] = style
        return style

    @staticmethod
    def _prepare_kokoro_text(text: str) -> str:
        import re

        cleaned = text.replace("—", ", ").replace("–", ", ").replace("...", ". ")
        cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", cleaned)
        cleaned = " ".join(cleaned.split()).strip()
        if cleaned and cleaned[-1] not in ".!?":
            cleaned = f"{cleaned}."
        return cleaned

    @staticmethod
    def _split_for_kokoro(text: str, max_chars: int = 220) -> List[str]:
        import re

        if len(text) <= max_chars:
            return [text]
        parts = re.split(r"(?<=[.!?])\s+|(?<=[,;:])\s+", text)
        chunks: List[str] = []
        current = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) > max_chars:
                words = part.split()
                for w in words:
                    if not current:
                        current = w
                    elif len(current) + 1 + len(w) <= max_chars:
                        current = f"{current} {w}"
                    else:
                        chunks.append(current)
                        current = w
            elif not current:
                current = part
            elif len(current) + 1 + len(part) <= max_chars:
                current = f"{current} {part}"
            else:
                chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        return chunks or [text]

    @staticmethod
    def _parse_rate(rate: str) -> float:
        speed = 1.0
        r = (rate or "+0%").strip()
        if r.endswith("%"):
            try:
                speed = 1.0 + (float(r[:-1]) / 100.0)
            except ValueError:
                speed = 1.0
        return max(0.85, min(1.25, speed))

    @staticmethod
    def _postprocess_audio(samples, sr: int):
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32).flatten()
        if arr.size == 0:
            return arr

        # Trim dead leading/trailing silence while keeping 15ms natural margin
        nz = np.where(np.abs(arr) > 0.004)[0]
        if nz.size > 0:
            pad = int(sr * 0.015)
            start_idx = max(0, int(nz[0]) - pad)
            end_idx = min(arr.size, int(nz[-1]) + pad + 1)
            arr = arr[start_idx:end_idx]

        # Gentle 8ms fade-in/out to prevent clicks between stitched segments
        fade_len = min(int(sr * 0.008), arr.size // 4)
        if fade_len > 1:
            ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            arr = arr.copy()
            arr[:fade_len] *= ramp
            arr[-fade_len:] *= ramp[::-1]

        # Peak-normalize to -1.1 dBFS (~0.88) for consistent broadcast loudness
        peak = float(np.max(np.abs(arr)))
        if peak > 0.01:
            arr = arr * (0.88 / peak)

        return arr

    @classmethod
    def _synthesize_sync(cls, text: str, voice: str, out_path: Path, rate: str) -> None:
        import numpy as np
        import soundfile as sf

        speed = cls._parse_rate(rate)
        prepared = cls._prepare_kokoro_text(text)
        chunks = cls._split_for_kokoro(prepared)

        kokoro = cls._get_kokoro()
        audio_parts = []
        sr_out = 24000
        with cls._lock:
            voice_style = cls._resolve_voice_style(kokoro, voice)
            for idx, chunk in enumerate(chunks):
                samples, sr_out = kokoro.create(chunk, voice=voice_style, speed=speed, lang="en-us")
                audio_parts.append(np.asarray(samples, dtype=np.float32))
                if idx + 1 < len(chunks):
                    pause_ms = 60 if chunk.endswith((".", "!", "?")) else 25
                    audio_parts.append(np.zeros(int(sr_out * (pause_ms / 1000.0)), dtype=np.float32))

        merged = np.concatenate(audio_parts, axis=0) if len(audio_parts) > 1 else audio_parts[0]
        final_wav = cls._postprocess_audio(merged, sr_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), final_wav, sr_out)

    async def synthesize(
        self,
        text: str,
        lang_config: LanguageConfig,
        out_path: Path,
        voice_override: Optional[str] = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        retries: int = 3,
    ) -> None:
        import re

        voice = voice_override or "am_michael"
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                candidate = text if attempt == 0 else re.sub(r"[^\w\s.,!?;:'\"-]", " ", text)
                await asyncio.to_thread(self._synthesize_sync, candidate, voice, out_path, rate)
                if out_path.exists() and out_path.stat().st_size > 0:
                    return
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(0.3 * (2 ** attempt))
        if last_err:
            raise last_err


class OmniVoiceTTSEngine(TTSEngine):
    """
    k2-fsa/OmniVoice TTS engine supporting:
      1. Remote Cloud GPU server via OMNIVOICE_CLOUD_URL (recommended for 4GB VRAM localhost)
      2. Direct local GPU inference when `omnivoice` is installed on an 8GB+ VRAM machine
    """

    name = "omnivoice"
    _lock = threading.Lock()
    _local_model = None

    @classmethod
    def _get_local_model(cls):
        with cls._lock:
            if cls._local_model is None:
                import torch
                from omnivoice import OmniVoice  # type: ignore

                device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
                cls._local_model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device_map)
            return cls._local_model

    _doh_cache: Dict[str, str] = {}

    @classmethod
    def _request_with_doh_fallback(cls, method: str, url: str, **kwargs):
        import socket
        from urllib.parse import urlparse
        import requests

        try:
            return requests.request(method, url, **kwargs)
        except requests.exceptions.ConnectionError:
            parsed = urlparse(url)
            host = parsed.hostname
            if not host:
                raise
            ip = cls._doh_cache.get(host)
            if not ip:
                doh = requests.get(
                    "https://1.1.1.1/dns-query",
                    params={"name": host, "type": "A"},
                    headers={"accept": "application/dns-json"},
                    timeout=10,
                )
                doh.raise_for_status()
                answers = [a["data"] for a in doh.json().get("Answer", []) if a.get("type") == 1]
                if not answers:
                    raise
                ip = answers[0]
                cls._doh_cache[host] = ip

            orig_getaddrinfo = socket.getaddrinfo

            def _patched_getaddrinfo(h, p, *args, **kwargs_gai):
                if h == host:
                    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, p))]
                return orig_getaddrinfo(h, p, *args, **kwargs_gai)

            with cls._lock:
                socket.getaddrinfo = _patched_getaddrinfo
                try:
                    return requests.request(method, url, **kwargs)
                finally:
                    socket.getaddrinfo = orig_getaddrinfo

    @classmethod
    def check_health(cls) -> Dict[str, str]:
        cloud_url = (os.environ.get("OMNIVOICE_CLOUD_URL") or "").strip().rstrip("/")
        if not cloud_url:
            return {"mode": "local"}
        resp = cls._request_with_doh_fallback("GET", f"{cloud_url}/health", timeout=15)
        if resp.status_code >= 400:
            raise RuntimeError(f"OmniVoice /health failed (HTTP {resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        if data.get("status") != "ok":
            raise RuntimeError(f"OmniVoice /health returned unexpected payload: {data}")
        return data

    @classmethod
    def _split_long_text(cls, text: str, max_chars: int = 320) -> List[str]:
        import re

        clean = " ".join(text.split()).strip()
        if len(clean) <= max_chars:
            return [clean]
        parts = re.split(r"(?<=[.!?])\s+", clean)
        chunks: List[str] = []
        current = ""
        for part in parts:
            if not current:
                current = part
            elif len(current) + 1 + len(part) <= max_chars:
                current = f"{current} {part}"
            else:
                chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        return chunks or [clean]

    @classmethod
    def _synthesize_sync(
        cls,
        text: str,
        lang_code: str,
        voice: str,
        out_path: Path,
        rate: str,
    ) -> None:
        import numpy as np
        import soundfile as sf

        cloud_url = (os.environ.get("OMNIVOICE_CLOUD_URL") or "").strip().rstrip("/")
        text_chunks = cls._split_long_text(text)

        if cloud_url:
            wav_parts = []
            sr_val = 24000
            for chunk in text_chunks:
                resp = cls._request_with_doh_fallback(
                    "POST",
                    f"{cloud_url}/synthesize",
                    json={
                        "text": chunk,
                        "language": lang_code or "en",
                        "voice": voice,
                        "rate": rate,
                    },
                    timeout=120,
                )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"OmniVoice /synthesize failed (HTTP {resp.status_code}) at {cloud_url}: {resp.text[:400]}"
                    )
                if len(text_chunks) == 1:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(resp.content)
                    return
                import io
                data, sr_val = sf.read(io.BytesIO(resp.content), dtype="float32")
                wav_parts.append(data)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), np.concatenate(wav_parts, axis=0), sr_val)
            return

        model = cls._get_local_model()
        wav_parts = []
        with cls._lock:
            for chunk in text_chunks:
                audio = model.generate(
                    text=chunk,
                    instruct=voice or "male, young adult, moderate pitch, american accent",
                )
                first = audio[0] if isinstance(audio, (list, tuple)) else audio
                wav = first.squeeze(0).detach().cpu().float().numpy() if hasattr(first, "detach") else first
                wav_parts.append(wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), np.concatenate(wav_parts, axis=0), 24000)

    async def synthesize(
        self,
        text: str,
        lang_config: LanguageConfig,
        out_path: Path,
        voice_override: Optional[str] = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        retries: int = 3,
    ) -> None:
        voice = voice_override or "male, young adult, moderate pitch, american accent"
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                await asyncio.to_thread(
                    self._synthesize_sync, text, lang_config.code, voice, out_path, rate
                )
                if out_path.exists() and out_path.stat().st_size > 0:
                    return
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(0.5 * (2 ** attempt))
        if last_err:
            raise last_err


class TTSRegistry:
    """Registry allowing new TTS engines to be plugged in."""

    _engines: Dict[str, Type[TTSEngine]] = {
        EdgeTTSEngine.name: EdgeTTSEngine,
        GTTSEngine.name: GTTSEngine,
        KokoroTTSEngine.name: KokoroTTSEngine,
        OmniVoiceTTSEngine.name: OmniVoiceTTSEngine,
    }

    @classmethod
    def register(cls, engine_cls: Type[TTSEngine]) -> None:
        cls._engines[engine_cls.name.lower()] = engine_cls

    @classmethod
    def get(cls, name: str) -> TTSEngine:
        key = (name or "edge").strip().lower()
        if key not in cls._engines:
            available = ", ".join(sorted(cls._engines.keys()))
            raise ValueError(f"Unknown TTS engine '{name}'. Available engines: {available}")
        return cls._engines[key]()

    @classmethod
    def available_engines(cls) -> List[str]:
        return sorted(cls._engines.keys())
