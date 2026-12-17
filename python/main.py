"""CLI entry point for the Automated Video Dubbing System."""

import argparse
import sys
from pathlib import Path
from dubber.config import SUPPORTED_LANGUAGES
from dubber.pipeline import DubbingOptions, run_dubbing_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated YouTube Video Dubbing System (yt-dlp + Whisper + Edge-TTS + MoviePy)"
    )
    parser.add_argument("--url", type=str, help="YouTube video URL to dub")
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
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument("--voice", type=str, default=None, help="Optional Edge-TTS voice override")
    parser.add_argument("--gtts", action="store_true", help="Use gTTS instead of Edge-TTS")
    parser.add_argument(
        "--whisper-translate",
        action="store_true",
        help="Use Whisper built-in translation when target language is English",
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

    url = args.url
    if not url:
        if args.non_interactive:
            print("Error: --url is required in --non-interactive mode.", file=sys.stderr)
            return 1
        url = input("Enter YouTube URL: ").strip()
        if not url:
            print("Error: A valid YouTube URL is required.", file=sys.stderr)
            return 1

    # If target language wasn't explicitly passed and we're interactive, prompt before translation
    prompt_cb = None
    target_lang = args.target_lang or "en"
    if args.target_lang is None and not args.non_interactive:
        prompt_cb = prompt_target_language

    options = DubbingOptions(
        url=url,
        target_lang=target_lang,
        output_dir=Path(args.output_dir),
        whisper_model=args.whisper_model,
        voice=args.voice,
        prefer_gtts=args.gtts,
        use_whisper_translate=args.whisper_translate,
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
