"""Automated unit tests for speaker detection, pronunciation, timestamp sync, and FFprobe export."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dubber.audio_quality_checker import check_synthesized_coverage, detect_unexpected_gaps
from dubber.duplicate_detector import DuplicateTracker, clean_processing_phrase_loops
from dubber.mixer import (
    build_aligned_audio_track,
    merge_audio_with_video,
    validate_exported_video,
    verify_timeline_audio_presence,
)
from dubber.pronunciation_dictionary import apply_pronunciation_corrections
from dubber.speaker_detection import detect_speakers, extract_speaker_references, parse_speaker_voice_overrides
from dubber.synthesizer import SynthesizedSegment, _deduplicate_for_tts
from dubber.timestamp_sync import TimelineSegment, resolve_timeline_conflicts, split_long_sentence
from dubber.transcriber import (
    TranscriptSegment,
    probe_nvidia_gpu,
    select_whisper_model_for_vram,
    validate_and_clean_segments,
)
from dubber.translation_validator import validate_translations
from dubber.translator import TranslatedSegment, _clean_for_tts, _contains_devanagari, _is_valid_translation


def _write_tone_wav(path: Path, duration_sec: float, freq_hz: float = 440.0, sr: int = 44100) -> None:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (12000 * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


class TestTranscriptionValidation(unittest.TestCase):
    def test_empty_transcription_filtered(self):
        raw = [
            TranscriptSegment(0, 0.0, 1.0, "   "),
            TranscriptSegment(1, 1.0, 2.0, ""),
        ]
        self.assertEqual(validate_and_clean_segments(raw), [])

    def test_invalid_timestamps_filtered(self):
        raw = [
            TranscriptSegment(0, -1.0, 1.0, "Negative start"),
            TranscriptSegment(1, 3.0, 2.0, "End before start"),
            TranscriptSegment(2, 4.0, 4.0, "Zero duration"),
            TranscriptSegment(3, 5.0, 7.5, "Valid Hindi segment"),
        ]
        cleaned = validate_and_clean_segments(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0].text, "Valid Hindi segment")

    def test_duplicate_and_hallucination_filtered(self):
        raw = [
            TranscriptSegment(0, 0.0, 2.0, "Hello everyone welcome back"),
            TranscriptSegment(1, 2.0, 4.0, "Hello everyone welcome back"),
            TranscriptSegment(2, 4.0, 6.0, "ha ha ha ha ha", avg_logprob=-1.5, compression_ratio=3.0),
            TranscriptSegment(3, 6.0, 8.0, "Let us begin today's topic"),
        ]
        cleaned = validate_and_clean_segments(raw)
        self.assertEqual(len(cleaned), 2)

    def test_phrase_loop_and_overlapping_duplicate_removed(self):
        cleaned_text, changed = clean_processing_phrase_loops("यह बहुत अच्छा है यह बहुत अच्छा है")
        self.assertTrue(changed)
        self.assertEqual(cleaned_text, "यह बहुत अच्छा है")
        # Preserve legitimate 1-word conversational emphasis
        natural, nat_changed = clean_processing_phrase_loops("no no wait a minute")
        self.assertFalse(nat_changed)
        self.assertEqual(natural, "no no wait a minute")

        tracker = DuplicateTracker()
        raw = [
            TranscriptSegment(0, 0.0, 3.0, "Welcome to Mumbai today"),
            TranscriptSegment(1, 2.2, 4.5, "Welcome to Mumbai today"),
        ]
        cleaned = validate_and_clean_segments(raw, tracker=tracker)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(tracker.to_report()["total_duplicates_corrected"], 1)

    def test_gpu_vram_model_selection_and_validation_reports(self):
        self.assertEqual(select_whisper_model_for_vram("auto", {"cuda_available": True, "vram_free_mb": 6000}), "large-v3")
        self.assertEqual(select_whisper_model_for_vram("auto", {"cuda_available": True, "vram_free_mb": 3500}), "medium")
        self.assertEqual(select_whisper_model_for_vram("auto", {"cuda_available": False, "vram_free_mb": 0}), "base")
        gpu = probe_nvidia_gpu()
        self.assertIn("cuda_available", gpu)

        rep = validate_translations([TranslatedSegment(0, 0.0, 1.0, "नमस्ते", "नमस्ते")], target_lang="en")
        self.assertEqual(rep["untranslated_hindi_count"], 1)

        cov = check_synthesized_coverage([TranslatedSegment(0, 0.0, 1.0, "a", "Hello")], [])
        self.assertEqual(cov["missing_indices"], [0])

    def test_translation_dedup_and_tts_dedup(self):
        self.assertEqual(_clean_for_tts("Hello world. Hello world."), "Hello world.")
        segs = [
            TranslatedSegment(0, 0.0, 2.0, "a", "Hello"),
            TranslatedSegment(0, 0.0, 2.0, "a", "Hello"),
            TranslatedSegment(1, 2.0, 4.0, "b", "World"),
        ]
        self.assertEqual(len(_deduplicate_for_tts(segs)), 2)


class TestTranslationValidation(unittest.TestCase):
    def test_devanagari_and_empty_rejected_for_english(self):
        self.assertTrue(_contains_devanagari("नमस्ते"))
        self.assertFalse(_is_valid_translation("नमस्ते दोस्तों", "en"))
        self.assertFalse(_is_valid_translation("   ", "en"))
        self.assertFalse(_is_valid_translation("yes yes yes yes yes yes yes yes", "en"))
        self.assertTrue(_is_valid_translation("Hello friends, welcome back.", "en"))


class TestSpeakerDetectionAndPronunciation(unittest.TestCase):
    def test_multi_speaker_detection_and_voice_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "dialogue.wav"
            sr = 16000
            t1 = np.linspace(0, 2.0, sr * 2, endpoint=False)
            t2 = np.linspace(0, 2.0, sr * 2, endpoint=False)
            # Male-like F0 ~120Hz + harmonic, Female-like F0 ~220Hz + harmonic
            male = 12000 * (np.sin(2 * np.pi * 120 * t1) + 0.4 * np.sin(2 * np.pi * 240 * t1))
            female = 12000 * (np.sin(2 * np.pi * 220 * t2) + 0.4 * np.sin(2 * np.pi * 440 * t2))
            combined = np.concatenate([male, female]).astype(np.int16)

            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(combined.tobytes())

            segs = [
                TranscriptSegment(0, 0.0, 2.0, "Hello first speaker"),
                TranscriptSegment(1, 2.0, 4.0, "Hello second speaker"),
            ]
            spk_ids, profiles = detect_speakers(wav_path, segs)
            self.assertEqual(len(set(spk_ids)), 2)
            self.assertEqual(profiles[spk_ids[0]].gender, "male")
            self.assertEqual(profiles[spk_ids[1]].gender, "female")
            self.assertNotEqual(profiles[spk_ids[0]].voice, profiles[spk_ids[1]].voice)

            refs = extract_speaker_references(wav_path, segs, spk_ids, profiles, Path(tmp) / "refs")
            self.assertEqual(len(refs), 2)
            self.assertTrue(refs["speaker_0"].exists() and refs["speaker_0"].stat().st_size > 1000)

            overrides = parse_speaker_voice_overrides("speaker_0=en-US-GuyNeural,speaker_1=en-US-AriaNeural")
            _, overridden = detect_speakers(wav_path, segs, voice_overrides=overrides)
            self.assertEqual(overridden["speaker_0"].voice, "en-US-GuyNeural")
            self.assertEqual(overridden["speaker_1"].voice, "en-US-AriaNeural")

    def test_pronunciation_dictionary_whole_word_matching(self):
        us_out = apply_pronunciation_corrections("Namaste! Mumbai and Delhi are great.", voice="en-US-JennyNeural")
        self.assertIn("Nuh-muh-stay", us_out)
        self.assertIn("Mum-bye", us_out)
        self.assertIn("Del-lee", us_out)

        in_out = apply_pronunciation_corrections("Iltutmish visited Mumbai.", voice="en-IN-NeerjaNeural")
        self.assertIn("Il-toot-mish", in_out)
        self.assertIn("Mumbai", in_out)  # en-IN natively pronounces Mumbai


class TestTimestampSyncAndExport(unittest.TestCase):
    def test_conflict_resolution_and_sentence_splitting(self):
        segs = [
            TimelineSegment(0, 10.0, 14.0, "speaker_0", "en-IN-PrabhatNeural", Path("a.mp3"), original_duration=6.0),
            TimelineSegment(1, 14.0, 17.0, "speaker_1", "en-IN-NeerjaNeural", Path("b.mp3"), original_duration=2.0),
        ]
        resolved = resolve_timeline_conflicts(segs, total_duration_sec=20.0, max_natural_speed=1.35)
        self.assertLessEqual(resolved[0].speed_applied, 1.35)
        self.assertGreaterEqual(resolved[1].placed_start, resolved[0].placed_end)

        clauses = split_long_sentence(
            "When Iltutmish arrived in Delhi, the empire was unstable, and he rebuilt the administration carefully.",
            max_chars=55,
        )
        self.assertGreaterEqual(len(clauses), 2)

    def test_timeline_presence_detects_missing_audio(self):
        pcm = np.zeros(44100 * 4, dtype=np.int16)
        pcm[0:44100] = 8000
        silent = verify_timeline_audio_presence(pcm, [(0, 0, 44100), (1, 44100, 88200)])
        self.assertEqual(silent, [1])

    def test_build_aligned_audio_and_ffprobe_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip1 = tmp_dir / "clip1.wav"
            clip2 = tmp_dir / "clip2.wav"
            _write_tone_wav(clip1, duration_sec=1.6, freq_hz=440.0)
            _write_tone_wav(clip2, duration_sec=1.0, freq_hz=660.0)

            segs = [
                SynthesizedSegment(0, 0.5, 1.5, clip1, 1.6, "First sentence", "edge", "speaker_0", "en-IN-PrabhatNeural"),
                SynthesizedSegment(1, 1.8, 3.5, clip2, 1.0, "Second sentence", "edge", "speaker_1", "en-IN-NeerjaNeural"),
            ]
            dubbed_mp3 = tmp_dir / "dubbed.mp3"
            build_aligned_audio_track(segs, total_duration_sec=4.0, work_dir=tmp_dir, output_audio_path=dubbed_mp3)
            self.assertTrue(dubbed_mp3.exists() and dubbed_mp3.stat().st_size > 1000)

            src_video = tmp_dir / "src.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=4",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(src_video),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

            out_video = tmp_dir / "out.mp4"
            merge_audio_with_video(src_video, dubbed_mp3, out_video)
            stats = validate_exported_video(out_video)
            self.assertGreater(stats["video_duration"], 3.5)
            self.assertGreater(stats["audio_duration"], 3.5)
            self.assertEqual(stats["width"], 320)

    def test_validate_exported_video_fails_without_audio_or_silent_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            no_audio_mp4 = Path(tmp) / "no_audio.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2",
                    "-an", "-c:v", "libx264", str(no_audio_mp4),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with self.assertRaises(RuntimeError):
                validate_exported_video(no_audio_mp4)

            silent_mp4 = Path(tmp) / "silent_audio.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(silent_mp4),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with self.assertRaises(RuntimeError):
                validate_exported_video(silent_mp4)


if __name__ == "__main__":
    unittest.main()
