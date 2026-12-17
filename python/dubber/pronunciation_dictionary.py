"""Context-aware Hindi pronunciation dictionary for natural English TTS."""

import re
from typing import Dict, Optional

# Phonetic hints tuned primarily for US/neutral voices; Indian English voices
# (en-IN-*) natively pronounce most Indian cities/names well and only need
# gentle phrasing adjustments on tricky transliterations.
PRONUNCIATION_MAP_GENERAL: Dict[str, str] = {
    "Mumbai": "Mum-bye",
    "Delhi": "Del-lee",
    "Namaste": "Nuh-muh-stay",
    "Namaskar": "Nuh-muh-skaar",
    "Pranam": "Pruh-naam",
    "Bharat": "Bhaa-rut",
    "Dharma": "Dhur-muh",
    "Karma": "Kur-muh",
    "Ayurveda": "Aa-yur-vay-duh",
    "Diwali": "Dih-waa-lee",
    "Puja": "Poo-jaa",
    "Iltutmish": "Il-toot-mish",
    "Qutub": "Koo-tub",
    "Qutb": "Kootb",
    "Mughal": "Moo-gul",
    "Acha": "Ach-chaa",
    "Achha": "Ach-chaa",
    "Wiking": "Viking",
    "Yaar": "Yaar",
    "Bhai": "Brother",
    "Didi": "Dee-dee",
}

# Minimal targeted adjustments for Indian-English voices (en-IN-NeerjaNeural / PrabhatNeural)
# which already pronounce Mumbai, Delhi, Bharat, etc. natively.
PRONUNCIATION_MAP_IN_ENGLISH: Dict[str, str] = {
    "Iltutmish": "Il-toot-mish",
    "Qutub": "Ku-tub",
    "Qutb": "Kutb",
    "Namaste": "Namastey",
    "Pranam": "Pranaam",
    "Acha": "Achha",
    "Wiking": "Viking",
}


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement.lower()


def apply_pronunciation_corrections(
    text: str,
    voice: str = "en-IN-NeerjaNeural",
    custom_map: Optional[Dict[str, str]] = None,
) -> str:
    """
    Apply whole-word phonetic corrections for untranslated Hindi names, locations,
    and cultural expressions without blindly altering unrelated English words.
    """
    if not text or not text.strip():
        return text

    is_indian_voice = "en-IN" in (voice or "")
    active_map = dict(PRONUNCIATION_MAP_IN_ENGLISH if is_indian_voice else PRONUNCIATION_MAP_GENERAL)
    if custom_map:
        active_map.update(custom_map)

    result = text
    for word, phonetic in active_map.items():
        if word.lower() == phonetic.lower():
            continue
        pattern = re.compile(rf"\b{re.escape(word)}\b", flags=re.IGNORECASE)
        result = pattern.sub(lambda m: _match_case(m.group(0), phonetic), result)

    return result
