"""Configuration, language mappings, and voice defaults for the dubbing pipeline."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class LanguageConfig:
    code: str
    name: str
    default_voice: str
    female_voice: str
    gtts_lang: str


ENGLISH_VOICE_PRESETS = {
    "prabhat": "en-IN-PrabhatNeural",
    "andrew_multi": "en-US-AndrewMultilingualNeural",
    "guy": "en-US-GuyNeural",
    "neerja": "en-IN-NeerjaNeural",
    "jenny": "en-US-JennyNeural",
    "aria": "en-US-AriaNeural",
    "andrew": "en-US-AndrewNeural",
}

SUPPORTED_LANGUAGES: Dict[str, LanguageConfig] = {
    "en": LanguageConfig("en", "English", "en-US-AndrewMultilingualNeural", "en-IN-NeerjaNeural", "en"),
    "es": LanguageConfig("es", "Spanish", "es-ES-AlvaroNeural", "es-ES-ElviraNeural", "es"),
    "fr": LanguageConfig("fr", "French", "fr-FR-HenriNeural", "fr-FR-DeniseNeural", "fr"),
    "de": LanguageConfig("de", "German", "de-DE-ConradNeural", "de-DE-KatjaNeural", "de"),
    "hi": LanguageConfig("hi", "Hindi", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "hi"),
    "ja": LanguageConfig("ja", "Japanese", "ja-JP-KeitaNeural", "ja-JP-NanamiNeural", "ja"),
    "ko": LanguageConfig("ko", "Korean", "ko-KR-InJoonNeural", "ko-KR-SunHiNeural", "ko"),
    "pt": LanguageConfig("pt", "Portuguese", "pt-BR-AntonioNeural", "pt-BR-FranciscaNeural", "pt"),
    "it": LanguageConfig("it", "Italian", "it-IT-DiegoNeural", "it-IT-ElsaNeural", "it"),
    "zh-cn": LanguageConfig("zh-cn", "Chinese (Simplified)", "zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural", "zh-cn"),
    "ar": LanguageConfig("ar", "Arabic", "ar-SA-HamedNeural", "ar-SA-ZariyahNeural", "ar"),
    "ru": LanguageConfig("ru", "Russian", "ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural", "ru"),
}

# Common aliases users might type in the terminal prompt
LANGUAGE_ALIASES: Dict[str, str] = {
    "english": "en",
    "spanish": "es",
    "espanol": "es",
    "french": "fr",
    "francais": "fr",
    "german": "de",
    "deutsch": "de",
    "hindi": "hi",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "italian": "it",
    "chinese": "zh-cn",
    "mandarin": "zh-cn",
    "zh": "zh-cn",
    "arabic": "ar",
    "russian": "ru",
}


def resolve_language(user_input: str) -> LanguageConfig:
    """Normalize a user-provided language name or ISO code into a LanguageConfig."""
    cleaned = (user_input or "en").strip().lower()
    if not cleaned:
        cleaned = "en"
    code = LANGUAGE_ALIASES.get(cleaned, cleaned)
    if code in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[code]

    # Fallback for valid ISO codes not in the preset voice table
    return LanguageConfig(
        code=code,
        name=code.upper(),
        default_voice="en-US-AndrewNeural",
        female_voice="en-US-AriaNeural",
        gtts_lang=code,
    )
