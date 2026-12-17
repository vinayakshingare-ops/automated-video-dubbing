"""Multi-speaker detection (pyannote.audio optional + local acoustic diarization)."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import wave
import numpy as np
from .transcriber import TranscriptSegment

MALE_VOICE_POOL = [
    "en-IN-PrabhatNeural",
    "en-US-GuyNeural",
    "en-US-ChristopherNeural",
]

FEMALE_VOICE_POOL = [
    "en-IN-NeerjaNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
]


@dataclass
class SpeakerProfile:
    speaker_id: str
    gender: str  # "male" | "female"
    voice: str
    median_f0_hz: float
    segment_count: int
    reference_wav: Optional[Path] = None


def extract_speaker_references(
    wav_path: Path,
    segments: List[TranscriptSegment],
    speaker_ids: List[str],
    profiles: Dict[str, SpeakerProfile],
    refs_dir: Path,
    target_duration_sec: float = 15.0,
) -> Dict[str, Path]:
    """
    Extract clean reference audio WAVs (10-25s) per detected speaker from the
    original Hindi audio track for cross-lingual voice cloning.
    """
    refs_dir.mkdir(parents=True, exist_ok=True)
    sr, audio = _read_wav_mono_float(wav_path)
    ref_paths: Dict[str, Path] = {}

    for spk_id in sorted(profiles.keys()):
        candidates = []
        for idx, seg in enumerate(segments):
            if idx < len(speaker_ids) and speaker_ids[idx] == spk_id:
                dur = seg.end - seg.start
                if dur < 1.2:
                    continue
                s_i = max(0, int(seg.start * sr))
                e_i = min(len(audio), int(seg.end * sr))
                sl = audio[s_i:e_i]
                if sl.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(sl ** 2)))
                if rms >= 0.01:
                    candidates.append((dur * min(rms, 0.2), dur, sl))

        # Fallback: include shorter segments if no >=1.2s clips existed
        if not candidates:
            for idx, seg in enumerate(segments):
                if idx < len(speaker_ids) and speaker_ids[idx] == spk_id:
                    s_i = max(0, int(seg.start * sr))
                    e_i = min(len(audio), int(seg.end * sr))
                    sl = audio[s_i:e_i]
                    if sl.size > 0:
                        candidates.append((seg.end - seg.start, seg.end - seg.start, sl))

        if not candidates:
            continue

        # Sort by quality score descending, pick up to target_duration_sec
        candidates.sort(key=lambda item: item[0], reverse=True)
        chosen: List[np.ndarray] = []
        accum_sec = 0.0
        pause = np.zeros(int(sr * 0.12), dtype=np.float32)

        for _, dur, sl in candidates:
            chosen.append(sl)
            chosen.append(pause)
            accum_sec += dur
            if accum_sec >= target_duration_sec:
                break

        merged = np.clip(np.concatenate(chosen), -1.0, 1.0)
        pcm = (merged * 32767.0).astype(np.int16)
        out_wav = refs_dir / f"{spk_id}_ref.wav"
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        ref_paths[spk_id] = out_wav
        profiles[spk_id].reference_wav = out_wav

    return ref_paths


def _read_wav_mono_float(wav_path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return sr, data


def _estimate_f0_and_features(samples: np.ndarray, sr: int) -> Optional[Tuple[float, np.ndarray]]:
    """
    Estimate fundamental frequency F0 (Hz) via normalized autocorrelation and
    compute a compact spectral feature vector (F0, spectral centroid, band ratios).
    Returns None if the slice is mostly silent.
    """
    if samples.size < int(sr * 0.25):
        return None
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms < 0.008:
        return None

    frame_len = int(sr * 0.04)  # 40ms
    hop_len = int(sr * 0.02)    # 20ms
    min_lag = max(1, int(sr / 300.0))  # 300 Hz max F0
    max_lag = min(frame_len - 1, int(sr / 70.0))  # 70 Hz min F0

    f0_values: List[float] = []
    centroids: List[float] = []
    low_ratios: List[float] = []

    win = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    for start in range(0, len(samples) - frame_len, hop_len):
        frame = samples[start : start + frame_len]
        energy = float(np.mean(frame ** 2))
        if energy < (rms ** 2) * 0.25:
            continue

        centered = (frame - np.mean(frame)) * win
        ac = np.correlate(centered, centered, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac_norm = ac / ac[0]
        search = ac_norm[min_lag:max_lag]
        if search.size == 0:
            continue
        peak_idx = int(np.argmax(search))
        if search[peak_idx] > 0.35:
            f0 = sr / float(min_lag + peak_idx)
            f0_values.append(f0)

        mag = np.abs(np.fft.rfft(centered))
        mag_sum = float(np.sum(mag)) + 1e-9
        centroids.append(float(np.sum(freqs * mag) / mag_sum))
        low_energy = float(np.sum(mag[(freqs >= 80) & (freqs <= 400)]))
        low_ratios.append(low_energy / mag_sum)

    if not f0_values:
        return None

    median_f0 = float(np.median(f0_values))
    med_centroid = float(np.median(centroids)) if centroids else 1000.0
    med_low = float(np.median(low_ratios)) if low_ratios else 0.3

    # Feature vector normalized for cosine similarity clustering
    feat = np.array(
        [median_f0 / 250.0, med_centroid / 2500.0, med_low * 2.0],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(feat))
    if norm > 0:
        feat /= norm
    return median_f0, feat


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def parse_speaker_voice_overrides(override_str: Optional[str]) -> Dict[str, str]:
    """Parse 'speaker_0=en-IN-PrabhatNeural,speaker_1=en-IN-NeerjaNeural'."""
    mapping: Dict[str, str] = {}
    if not override_str:
        return mapping
    for item in override_str.split(","):
        if "=" in item:
            spk, voice = item.split("=", 1)
            spk, voice = spk.strip(), voice.strip()
            if spk and voice:
                mapping[spk] = voice
    return mapping


def _try_pyannote_diarization(wav_path: Path) -> Optional[List[Tuple[float, float, str]]]:
    """Use pyannote.audio if installed and HF_TOKEN is configured."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return None
    try:
        from pyannote.audio import Pipeline  # type: ignore
    except ImportError:
        return None

    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )
        diarization = pipeline(str(wav_path))
        turns: List[Tuple[float, float, str]] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append((float(turn.start), float(turn.end), str(speaker)))
        return turns or None
    except Exception:
        return None


def detect_speakers(
    wav_path: Path,
    segments: List[TranscriptSegment],
    default_voice: str = "en-IN-NeerjaNeural",
    voice_overrides: Optional[Dict[str, str]] = None,
    enabled: bool = True,
    max_speakers: int = 4,
) -> Tuple[List[str], Dict[str, SpeakerProfile]]:
    """
    Identify speakers for each transcript segment and assign consistent English
    TTS voices per speaker.

    Uses pyannote.audio when available + HF_TOKEN is set; otherwise uses local
    acoustic pitch/spectral clustering with hysteresis to avoid erratic switches.
    """
    if not segments:
        return [], {}

    overrides = voice_overrides or {}
    if not enabled:
        spk_id = "speaker_0"
        voice = overrides.get(spk_id, default_voice)
        profile = SpeakerProfile(spk_id, "female" if "Neerja" in voice or "Jenny" in voice else "male", voice, 0.0, len(segments))
        return [spk_id] * len(segments), {spk_id: profile}

    sr, audio = _read_wav_mono_float(wav_path)

    # Optional pyannote turns
    pyannote_turns = _try_pyannote_diarization(wav_path)
    assigned_ids: List[str] = []
    seg_f0s: List[Optional[float]] = []

    if pyannote_turns:
        label_map: Dict[str, str] = {}
        for seg in segments:
            mid = (seg.start + seg.end) / 2.0
            best_spk = "SPEAKER_00"
            best_overlap = -1.0
            for t_start, t_end, label in pyannote_turns:
                overlap = max(0.0, min(seg.end, t_end) - max(seg.start, t_start))
                if overlap > best_overlap or (t_start <= mid <= t_end and best_overlap <= 0):
                    best_overlap = overlap
                    best_spk = label
            if best_spk not in label_map:
                label_map[best_spk] = f"speaker_{len(label_map)}"
            assigned_ids.append(label_map[best_spk])

            s_idx = max(0, int(seg.start * sr))
            e_idx = min(len(audio), int(seg.end * sr))
            feats = _estimate_f0_and_features(audio[s_idx:e_idx], sr)
            seg_f0s.append(feats[0] if feats else None)
    else:
        # Local acoustic speaker clustering
        clusters: List[Dict] = []  # [{"id": str, "centroid": np.ndarray, "f0s": [], "count": int}]
        last_spk = "speaker_0"

        for seg in segments:
            s_idx = max(0, int(seg.start * sr))
            e_idx = min(len(audio), int(seg.end * sr))
            dur = seg.end - seg.start
            feats = _estimate_f0_and_features(audio[s_idx:e_idx], sr)

            if feats is None or (dur < 1.1 and clusters):
                # Keep previous speaker on very short/uncertain segments
                assigned_ids.append(last_spk)
                seg_f0s.append(feats[0] if feats else None)
                continue

            f0, vec = feats
            seg_f0s.append(f0)

            if not clusters:
                clusters.append({"id": "speaker_0", "centroid": vec.copy(), "f0s": [f0], "count": 1})
                assigned_ids.append("speaker_0")
                last_spk = "speaker_0"
                continue

            best_cluster = None
            best_sim = -1.0
            for cl in clusters:
                sim = _cosine_similarity(vec, cl["centroid"])
                f0_diff = abs(f0 - float(np.median(cl["f0s"])))
                # Penalize large pitch shifts (e.g. male ~120Hz vs female ~210Hz)
                if f0_diff > 45.0:
                    sim -= 0.15
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = cl

            if best_cluster is not None and (best_sim >= 0.94 or len(clusters) >= max_speakers):
                c = best_cluster["count"]
                best_cluster["centroid"] = (best_cluster["centroid"] * c + vec) / (c + 1)
                best_cluster["f0s"].append(f0)
                best_cluster["count"] += 1
                spk_id = best_cluster["id"]
            else:
                spk_id = f"speaker_{len(clusters)}"
                clusters.append({"id": spk_id, "centroid": vec.copy(), "f0s": [f0], "count": 1})

            assigned_ids.append(spk_id)
            last_spk = spk_id

    # Build consistent SpeakerProfile & voice assignments
    f0_by_speaker: Dict[str, List[float]] = {}
    counts: Dict[str, int] = {}
    for spk, f0_val in zip(assigned_ids, seg_f0s):
        counts[spk] = counts.get(spk, 0) + 1
        if f0_val is not None:
            f0_by_speaker.setdefault(spk, []).append(f0_val)

    profiles: Dict[str, SpeakerProfile] = {}
    male_idx = 0
    female_idx = 0

    for spk in sorted(counts.keys()):
        f0_list = f0_by_speaker.get(spk, [])
        median_f0 = float(np.median(f0_list)) if f0_list else 0.0
        # 162 Hz is standard acoustic split between adult male (~85-155 Hz) and female (~165-255 Hz)
        gender = "male" if (0.0 < median_f0 < 162.0) else "female"

        if spk in overrides:
            voice = overrides[spk]
        elif len(counts) == 1:
            voice = default_voice
        elif gender == "male":
            voice = MALE_VOICE_POOL[male_idx % len(MALE_VOICE_POOL)]
            male_idx += 1
        else:
            voice = FEMALE_VOICE_POOL[female_idx % len(FEMALE_VOICE_POOL)]
            female_idx += 1

        profiles[spk] = SpeakerProfile(
            speaker_id=spk,
            gender=gender,
            voice=voice,
            median_f0_hz=median_f0,
            segment_count=counts[spk],
        )

    return assigned_ids, profiles
