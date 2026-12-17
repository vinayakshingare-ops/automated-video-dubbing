"""Automated unit tests for transcription validation, translation guards, audio sync, and FFprobe export."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dubber.mixer import (
    build_aligned_audio_track,
    merge_audio_with_video,
    validate_exported_video,
    verify_timeline_audio_presence,
)
from dubber.synthesizer import SynthesizedSegment
from dubber.transcriber import TranscriptSegment, validate_and_clean_segments
from dubber.translator import _contains_devanagari, _is_valid_translation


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
        self.assertEqual(cleaned[0].text, "Hello everyone welcome back")
        self.assertEqual(cleaned[1].text, "Let us begin today's topic")


class TestTranslationValidation(unittest.TestCase):
    def test_devanagari_and_empty_rejected_for_english(self):
        self.assertTrue(_contains_devanagari("नमस्ते"))
        self.assertFalse(_is_valid_translation("नमस्ते दोस्तों", "en"))
        self.assertFalse(_is_valid_translation("   ", "en"))
        self.assertFalse(_is_valid_translation("yes yes yes yes yes yes yes yes", "en"))
        self.assertTrue(_is_valid_translation("Hello friends, welcome back.", "en"))


class TestAudioSyncAndExport(unittest.TestCase):
    def test_timeline_presence_detects_missing_audio(self):
        pcm = np.zeros(44100 * 4, dtype=np.int16)
        pcm[0:44100] = 8000  # Segment 0 has audio
        # Segment 1 (44100..88200) is silent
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
                SynthesizedSegment(0, 0.5, 1.5, clip1, 1.6, "First sentence", "edge"),
                SynthesizedSegment(1, 1.8, 3.5, clip2, 1.0, "Second sentence", "edge"),
            ]
            dubbed_mp3 = tmp_dir / "dubbed.mp3"
            build_aligned_audio_track(segs, total_duration_sec=4.0, work_dir=tmp_dir, output_audio_path=dubbed_mp3)
            self.assertTrue(dubbed_mp3.exists() and dubbed_mp3.stat().st_size > 1000)

            # Create a 4s test video with original audio, then strip & replace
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

    def test_validate_exported_video_fails_without_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            no_audio_mp4 = Path(tmp) / "silent.mp4"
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


if __name__ == "__main__":
    unittest.main()
