"""Optional IndicTrans2 translation engine for Indic-to-English (from radhikaraikar/dubbing_Project)."""

from typing import List

WHISPER_TO_FLORES = {
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "ur": "urd_Arab",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "or": "ory_Orya",
    "as": "asm_Beng",
    "ne": "npi_Deva",
    "sa": "san_Deva",
}

_model = None
_tokenizer = None
_processor = None


def is_indic(whisper_lang_code: str) -> bool:
    return (whisper_lang_code or "").lower() in WHISPER_TO_FLORES


def _load_model() -> None:
    """Lazy-load IndicTrans2 only when IndicTransToolkit is installed."""
    global _model, _tokenizer, _processor
    if _model is not None:
        return

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from IndicTransToolkit.processor import IndicProcessor  # type: ignore

    model_name = "ai4bharat/indictrans2-indic-en-1B"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True).to(device)
    _processor = IndicProcessor(inference=True)
    _model.eval()


def translate_batch(texts: List[str], src_flores_code: str, batch_size: int = 8) -> List[str]:
    """Translate a list of Indic-language strings to English via IndicTrans2."""
    import torch

    _load_model()
    device = next(_model.parameters()).device
    results: List[str] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        preprocessed = _processor.preprocess_batch(batch, src_lang=src_flores_code, tgt_lang="eng_Latn")
        inputs = _tokenizer(preprocessed, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            generated = _model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=5,
            )
        decoded = _tokenizer.batch_decode(generated, skip_special_tokens=True)
        postprocessed = _processor.postprocess_batch(decoded, lang="eng_Latn")
        results.extend(postprocessed)

    return results
