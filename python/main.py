"""CLI entry point for the Automated Video Dubbing System."""

import argparse
import sys
from pathlib import Path
from dubber.config import SUPPORTED_LANGUAGES
from dubber.pipeline import DubbingOptions, run_dubbing_pipeline
from dubber.tts_engines import TTSRegistry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated YouTube Video Dubbing System (yt-dlp + faster-whisper + Pluggable TTS + FFmpeg)"
    )
    parser.add_argument("--url", type=str, help="YouTube video URL to dub")
    parser.add_argument("--video-file", type=str, default=None, help="Path to a local MP4/video file to dub")
    parser.add_argument(
        "--source-lang",
        type=str,
        default="hi",
        help="Source audio language code (default: hi; use 'auto' for full-track auto-detection)",
    )
    parser.add_argument(
        "--target-lang",
        type=str,
        default=None,
        help="Target language code or name (e.g., en, es, fr, de, hi, ja)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory where the final dubbed MP4 will be saved",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="faster-whisper model size (default: small, optimized for 4GB VRAM)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device (default: auto, uses NVIDIA CUDA GPU when available)",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="auto",
        choices=["auto", "int8_float16", "float16", "int8"],
        help="faster-whisper compute precision (default: auto)",
    )
    parser.add_argument(
        "--tts-engine",
        type=str,
        default="edge",
        choices=TTSRegistry.available_engines(),
        help="Pluggable TTS engine to use (default: edge)",
    )
    parser.add_argument("--voice", type=str, default=None, help="Optional TTS voice override")
    parser.add_argument("--tts-rate", type=str, default="+2%", help="Edge-TTS speaking rate (e.g. '+2%%', '+10%%')")
    parser.add_argument("--tts-pitch", type=str, default="+1Hz", help="Edge-TTS pitch adjustment (e.g. '+1Hz', '-2Hz')")
    parser.add_argument(
        "--omnivoice-url",
        type=str,
        default=None,
        help="Cloud GPU OmniVoice server URL (e.g. https://xxxx.trycloudflare.com)",
    )
    parser.add_argument(
        "--no-multi-speaker",
        action="store_true",
        help="Disable multi-speaker detection and use a single voice",
    )
    parser.add_argument(
        "--speaker-voices",
        type=str,
        default=None,
        help="Manual speaker-to-voice map, e.g. 'speaker_0=en-IN-PrabhatNeural,speaker_1=en-IN-NeerjaNeural'",
    )
    parser.add_argument(
        "--preserve-bg-music",
        action="store_true",
        help="Attenuate original speech and sidechain-duck background ambience under English dub",
    )
    parser.add_argument("--gtts", action="store_true", help="Shorthand for --tts-engine gtts")
    parser.add_argument(
        "--whisper-translate",
        action="store_true",
        help="Use faster-whisper built-in translation when target language is English",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker count for chunked transcription, translation, and mixing (default: 4)",
    )
    parser.add_argument(
        "--chunk-duration",
        type=int,
        default=300,
        help="Audio chunk duration in seconds with disk checkpointing (default: 300 = 5 minutes)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Max segments per translation batch (default: 20)",
    )
    parser.add_argument(
        "--cookies",
        type=str,
        default=None,
        help="Path to Netscape-format YouTube cookies.txt (optional)",
    )
    parser.add_argument(
        "--cookies-from-browser",
        type=str,
        default=None,
        help="Browser name to read YouTube cookies from (e.g. chrome, edge, brave, firefox)",
    )
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate audio/video files")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive terminal prompts (for backend automation)",
    )
    parser.add_argument(
        "--json-events",
        action="store_true",
        help="Emit structured PROGRESS::JSON lines alongside terminal logs",
    )
    return parser.parse_args()


def prompt_target_language() -> str:
    """Prompt the user in the terminal to specify the target language before translation."""
    print("\nAvailable preset target languages:")
    codes = ", ".join(f"{cfg.code} ({cfg.name})" for cfg in SUPPORTED_LANGUAGES.values())
    print(f"  {codes}")
    choice = input("Specify target language for translation [default: en]: ").strip()
    return choice or "en"


def main() -> int:
    args = parse_args()

    url = args.url or ""
    video_file = Path(args.video_file) if args.video_file else None
    if not url and not video_file:
        if args.non_interactive:
            print("Error: --url or --video-file is required in --non-interactive mode.", file=sys.stderr)
            return 1
        url = input("Enter YouTube URL: ").strip()
        if not url:
            print("Error: A valid YouTube URL is required.", file=sys.stderr)
            return 1

    if args.omnivoice_url:
        import os
        os.environ["OMNIVOICE_CLOUD_URL"] = args.omnivoice_url.strip()

    prompt_cb = None
    target_lang = args.target_lang or "en"
    if args.target_lang is None and not args.non_interactive:
        prompt_cb = prompt_target_language

    options = DubbingOptions(
        url=url,
        video_file=video_file,
        target_lang=target_lang,
        source_lang=args.source_lang,
        output_dir=Path(args.output_dir),
        whisper_model=args.whisper_model,
        device=args.device,
        compute_type=args.compute_type,
        tts_engine=args.tts_engine,
        voice=args.voice,
        tts_rate=args.tts_rate,
        tts_pitch=args.tts_pitch,
        multi_speaker=not args.no_multi_speaker,
        speaker_voices=args.speaker_voices,
        preserve_bg_music=args.preserve_bg_music,
        prefer_gtts=args.gtts,
        use_whisper_translate=args.whisper_translate,
        workers=args.workers,
        chunk_duration=args.chunk_duration,
        batch_size=args.batch_size,
        cookies_file=Path(args.cookies) if args.cookies else None,
        cookies_from_browser=args.cookies_from_browser,
        keep_temp=args.keep_temp,
        json_events=args.json_events,
    )

    try:
        output_path = run_dubbing_pipeline(options, on_target_lang_prompt=prompt_cb)
        print(f"\nSuccess! Final dubbed video: {output_path}")
        return 0
    except KeyboardInterrupt:
        print("\nProcess cancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nDubbing failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
