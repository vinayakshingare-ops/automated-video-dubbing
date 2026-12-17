"""Pluggable TTS engine abstraction and registry for scalable speech synthesis."""

from abc import ABC, abstractmethod
import asyncio
from pathlib import Path
import time
from typing import Dict, List, Optional, Type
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
        retries: int = 3,
    ) -> None:
        """Synthesize `text` to an audio file at `out_path`."""


class EdgeTTSEngine(TTSEngine):
    """Microsoft Edge Neural TTS engine with async exponential-backoff retries."""

    name = "edge"

    async def synthesize(
        self,
        text: str,
        lang_config: LanguageConfig,
        out_path: Path,
        voice_override: Optional[str] = None,
        rate: str = "+0%",
        retries: int = 3,
    ) -> None:
        voice = voice_override or lang_config.default_voice
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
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
        retries: int = 3,
    ) -> None:
        await asyncio.to_thread(
            self._save_sync, text, lang_config.gtts_lang, out_path, retries
        )


class TTSRegistry:
    """Registry allowing new TTS engines to be plugged in."""

    _engines: Dict[str, Type[TTSEngine]] = {
        EdgeTTSEngine.name: EdgeTTSEngine,
        GTTSEngine.name: GTTSEngine,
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
