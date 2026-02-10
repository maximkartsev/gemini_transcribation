#!/usr/bin/env python3
"""
video_transcribe.py - Main CLI for video-to-timestamped-transcription (Gemini-only).

Full pipeline:
1. Extract audio from video (FFmpeg)
2. Convert to mono 16kHz
3. Segment into 5-minute parts
4. Transcribe with Gemini API
5. Clean trash words while preserving timestamps
6. Format punctuation using LLM (optional)
7. Save outputs (JSON, text)

Usage:
    python video_transcribe.py video.mp4
    python video_transcribe.py video.mp4 --output-dir ./transcripts
    python video_transcribe.py video.mp4 --no-clean
    python video_transcribe.py video.mp4 --format-punctuation
    python video_transcribe.py video.mp4 --format json txt
"""

import argparse
import json
import sys
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
from typing import List, Optional

from video_processor import VideoProcessor, SegmentInfo, parse_time_arg
from models import (
    TranscriptionResult,
    save_transcription_json,
    save_transcription_txt,
    format_timestamp
)
from trash_cleaner import TrashCleaner, CleanedTranscription, clean_transcription

# Gemini backend (requires GOOGLE_API_KEY)
try:
    from gemini_transcribe import GeminiTranscriber
    GEMINI_TRANSCRIBER_AVAILABLE = True
except ImportError:
    GEMINI_TRANSCRIBER_AVAILABLE = False

# Optional punctuation formatter (requires google-generativeai)
try:
    from punctuation_formatter import PunctuationFormatter
    PUNCTUATION_FORMATTER_AVAILABLE = True
except ImportError:
    PUNCTUATION_FORMATTER_AVAILABLE = False


class VideoTranscriptionService:
    """
    Main service for video-to-timestamped-transcription.

    Orchestrates the full pipeline with progress reporting.
    Uses Gemini API for transcription.
    """

    # Max 5 min segments to avoid Gemini API timeout (504 Deadline Exceeded)
    MAX_GEMINI_SEGMENT_DURATION = 300

    def __init__(
        self,
        language: str = 'uk-UA',
        model: str = 'gemini-2.5-flash',
        segment_duration: int = 300,  # 5 minutes (Gemini limit)
        clean_fillers: bool = True,
        format_punctuation: bool = False,
        gemini_api_key: str = None,
        timestamp_mode: str = 'none',
        test_mode: bool = False
    ):
        """
        Initialize the service.

        Args:
            language: Language code for transcription
            model: Gemini model to use (default: gemini-2.5-flash)
            segment_duration: Max segment duration in seconds (capped at 300s)
            clean_fillers: Whether to clean filler words
            format_punctuation: Whether to improve punctuation via LLM
            gemini_api_key: Google AI API key for transcription and formatting
            timestamp_mode: Timestamp granularity: 'none' (default), 'sentence', 'word'
            test_mode: Only process first segment for quick testing
        """
        self.language = language
        self.test_mode = test_mode
        self.segment_duration = min(segment_duration, self.MAX_GEMINI_SEGMENT_DURATION)
        self.clean_fillers = clean_fillers
        self.format_punctuation = format_punctuation
        self.gemini_api_key = gemini_api_key
        self.timestamp_mode = timestamp_mode

        # Initialize components
        self.video_processor = VideoProcessor()

        # Initialize Gemini transcriber
        if not GEMINI_TRANSCRIBER_AVAILABLE:
            raise ImportError(
                "google-generativeai package not installed. "
                "Install with: pip install google-generativeai"
            )
        self.transcriber = GeminiTranscriber(
            api_key=gemini_api_key,
            language=language,
            model=model,
            timestamp_mode=timestamp_mode
        )
        self.model = model

        self.cleaner = TrashCleaner(language=language)
        self.punctuation_formatter = None

        if format_punctuation:
            if not PUNCTUATION_FORMATTER_AVAILABLE:
                raise ImportError(
                    "Punctuation formatting requires google-generativeai. "
                    "Install with: pip install google-generativeai"
                )
            self.punctuation_formatter = PunctuationFormatter(
                api_key=gemini_api_key,
                language=language
            )

    def process(
        self,
        video_path: Path,
        output_dir: Path = None,
        keep_temp: bool = False,
        formats: List[str] = None,
        start_time: float = None,
        end_time: float = None
    ) -> dict:
        """
        Process a video file through the full pipeline.

        Args:
            video_path: Path to input video
            output_dir: Directory for outputs (default: same as video)
            keep_temp: Keep temporary audio files
            formats: Output formats ('json', 'txt', 'srt')
            start_time: Start time in seconds (trim from this point)
            end_time: End time in seconds (trim up to this point)

        Returns:
            Dictionary with results and output paths
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        if start_time is not None and end_time is not None and end_time <= start_time:
            raise ValueError(f"--end ({end_time}s) must be greater than --start ({start_time}s)")

        if output_dir is None:
            output_dir = video_path.parent
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if formats is None:
            formats = ['json', 'txt']

        # Create temp directory for intermediate files
        temp_dir = Path(tempfile.mkdtemp(prefix='video_transcribe_'))

        try:
            from video_processor import format_seconds

            print(f"\n{'='*60}")
            print("VIDEO TRANSCRIPTION SERVICE")
            print(f"{'='*60}")
            print(f"Input: {video_path}")
            print(f"Output: {output_dir}")
            if start_time is not None or end_time is not None:
                start_str = format_seconds(start_time) if start_time is not None else "0:00"
                end_str = format_seconds(end_time) if end_time is not None else "EOF"
                print(f"Time range: {start_str} - {end_str}")
            print(f"Backend: gemini")
            print(f"Language: {self.language}")
            print(f"Model: {self.model}")
            print(f"Timestamps: {self.timestamp_mode}")
            print(f"Clean fillers: {self.clean_fillers}")
            print(f"Format punctuation: {self.format_punctuation}")
            print(f"{'='*60}\n")

            # Calculate total steps
            total_steps = 4
            if self.format_punctuation:
                total_steps = 5

            # Step 1: Process video (extract, mono, segment)
            print(f"[1/{total_steps}] Processing video...")
            segments = self.video_processor.process_video_for_transcription(
                video_path,
                temp_dir,
                self.segment_duration,
                start_time=start_time,
                end_time=end_time
            )
            print(f"      Created {len(segments)} segment(s)")

            # Test mode: only process first segment
            if self.test_mode and len(segments) > 1:
                print(f"      TEST MODE: Using only first segment (of {len(segments)})")
                segments = segments[:1]

            # Get total duration
            total_duration = sum(seg.duration for seg in segments)
            print(f"      Total duration: {total_duration/60:.1f} minutes")

            # Estimate cost (Gemini 2.5 Flash: 25 tokens/sec audio, $1.00/1M tokens)
            tokens = total_duration * 25
            estimated_cost = tokens / 1_000_000 * 1.00
            print(f"      Estimated cost: ${estimated_cost:.3f} ({tokens:,.0f} tokens)")

            # Step 2: Transcribe
            print(f"\n[2/{total_steps}] Transcribing ({len(segments)} segment(s))...")

            def progress_cb(current, total, name):
                print(f"      [{current}/{total}] {name}")

            result = self.transcriber.transcribe_segments(
                segments,
                progress_callback=progress_cb
            )

            # Update source path to video
            result.source_path = str(video_path)
            result.total_duration = total_duration

            total_words = sum(seg.word_count for seg in result.segments)
            print(f"      Total words: {total_words}")

            # Step 3: Clean (optional)
            cleaning_stats = None
            if self.clean_fillers:
                print(f"\n[3/{total_steps}] Cleaning filler words...")
                cleaned = clean_transcription(result)
                result = cleaned.result
                cleaning_stats = cleaned.stats

                print(f"      Removed: {cleaning_stats.removed_count} words")
                print(f"      Remaining: {cleaning_stats.cleaned_word_count} words")
                if cleaning_stats.removed_by_type:
                    print(f"      By type: {cleaning_stats.removed_by_type}")
            else:
                print(f"\n[3/{total_steps}] Skipping filler cleaning")

            # Step 4: Format punctuation (optional)
            if self.format_punctuation and self.punctuation_formatter:
                print(f"\n[4/{total_steps}] Improving punctuation...")
                try:
                    result = self.punctuation_formatter.format_transcription(result)
                    print(f"      Punctuation improved successfully")
                except Exception as e:
                    print(f"      WARNING: Punctuation formatting failed: {e}")
                    print(f"      Continuing with original punctuation...")
            elif self.format_punctuation:
                print(f"\n[4/{total_steps}] Skipping punctuation (formatter not available)")

            # Step 5: Save outputs
            save_step = total_steps
            print(f"\n[{save_step}/{total_steps}] Saving outputs...")
            output_paths = {}
            base_name = video_path.stem

            if 'json' in formats:
                json_path = output_dir / f"{base_name}_timestamps.json"
                self._save_full_json(result, json_path, cleaning_stats)
                output_paths['json'] = json_path
                print(f"      JSON: {json_path}")

            if 'txt' in formats:
                txt_path = output_dir / f"{base_name}_transcript.txt"
                save_transcription_txt(result, txt_path)
                output_paths['txt'] = txt_path
                print(f"      TXT: {txt_path}")

            if 'srt' in formats:
                srt_path = output_dir / f"{base_name}.srt"
                self._save_srt(result, srt_path)
                output_paths['srt'] = srt_path
                print(f"      SRT: {srt_path}")

            # Summary
            print(f"\n{'='*60}")
            print("COMPLETE")
            print(f"{'='*60}")
            print(f"Duration: {total_duration/60:.1f} minutes")
            print(f"Words: {sum(seg.word_count for seg in result.segments)}")
            print(f"Outputs: {list(output_paths.keys())}")

            return {
                'success': True,
                'video_path': str(video_path),
                'duration': total_duration,
                'word_count': sum(seg.word_count for seg in result.segments),
                'segments': len(result.segments),
                'cleaning_stats': cleaning_stats.to_dict() if cleaning_stats else None,
                'outputs': {k: str(v) for k, v in output_paths.items()}
            }

        finally:
            # Cleanup temp files
            if not keep_temp and temp_dir.exists():
                shutil.rmtree(temp_dir)
                print(f"\nCleaned up temporary files")

    def _save_full_json(
        self,
        result: TranscriptionResult,
        output_path: Path,
        cleaning_stats=None
    ):
        """Save full JSON with all metadata."""
        data = result.to_dict()

        if cleaning_stats:
            data['cleaning_stats'] = cleaning_stats.to_dict()

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_srt(self, result: TranscriptionResult, output_path: Path):
        """Save as SRT subtitle format."""
        lines = []
        counter = 1

        for seg in result.segments:
            for phrase in seg.phrases:
                start = self._format_srt_time(phrase.start)
                end = self._format_srt_time(phrase.end)

                lines.append(str(counter))
                lines.append(f"{start} --> {end}")
                lines.append(phrase.text)
                lines.append('')  # Empty line
                counter += 1

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

    @staticmethod
    def _format_srt_time(seconds: float) -> str:
        """Format as SRT timestamp: HH:MM:SS,mmm"""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    """CLI entry point."""
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(
        description='Video to Timestamped Transcription (Gemini)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic transcription (default: no timestamps, most reliable)
  python video_transcribe.py lecture.mp4

  # Transcribe only a portion of the video (2:00 to 10:00)
  python video_transcribe.py lecture.mp4 --start 2:00 --end 10:00

  # Transcribe from 1 hour mark to the end
  python video_transcribe.py lecture.mp4 --start 1:00:00

  # Transcribe only the first 5 minutes
  python video_transcribe.py lecture.mp4 --end 5:00

  # With sentence-level timestamps (good for subtitles)
  python video_transcribe.py lecture.mp4 --timestamps sentence

  # With word-level timestamps (detailed but less reliable)
  python video_transcribe.py lecture.mp4 --timestamps word

  # Specify output directory
  python video_transcribe.py lecture.mp4 --output-dir ./transcripts

  # Skip filler word cleaning
  python video_transcribe.py lecture.mp4 --no-clean

  # Generate SRT subtitles
  python video_transcribe.py lecture.mp4 --format json txt srt

  # Improve punctuation with LLM post-processing
  python video_transcribe.py lecture.mp4 --format-punctuation

  # Keep temporary files for debugging
  python video_transcribe.py lecture.mp4 --keep-temp

Timestamp granularity:
  --timestamps none     Most reliable (~99% success), no timing data
  --timestamps sentence Good for subtitles (~95% success), sentence timing
  --timestamps word     Detailed but often fails (~70% success due to large JSON)

Cost estimate (Gemini 2.5 Flash):
  ~$0.0015/minute (1-hour ≈ $0.09, 3-hour lecture ≈ $0.27)

Note: Audio is split into 5-minute segments to avoid Gemini API timeout.
        """
    )

    parser.add_argument('video', type=Path, help='Input video file')
    parser.add_argument('--output-dir', '-o', type=Path,
                        help='Output directory (default: same as video)')
    parser.add_argument('--language', '-l', default='uk-UA',
                        help='Language code (default: uk-UA)')
    parser.add_argument('--model', '-m', default='gemini-2.5-flash',
                        help='Gemini model (default: gemini-2.5-flash)')
    parser.add_argument('--format', '-f', nargs='+',
                        default=['json', 'txt'],
                        choices=['json', 'txt', 'srt'],
                        help='Output formats (default: json txt)')
    parser.add_argument('--no-clean', action='store_true',
                        help='Skip filler word cleaning')
    parser.add_argument('--format-punctuation', '-p', action='store_true',
                        help='Improve punctuation using LLM (requires GOOGLE_API_KEY)')
    parser.add_argument('--gemini-api-key', type=str,
                        help='Google AI API key (overrides GOOGLE_API_KEY from .env)')
    parser.add_argument('--keep-temp', action='store_true',
                        help='Keep temporary audio files')
    parser.add_argument('--segment-duration', type=int, default=300,
                        help='Segment duration in seconds (default: 300 = 5 min, max: 300)')
    parser.add_argument('--timestamps', '-t',
                        choices=['none', 'sentence', 'word'],
                        default='none',
                        help='Timestamp granularity: '
                             'none (default, most reliable), '
                             'sentence (good for subtitles), '
                             'word (detailed but less reliable due to large JSON responses)')
    parser.add_argument('--start', '-s', type=parse_time_arg, default=None,
                        help='Start time (seconds, MM:SS, or HH:MM:SS). '
                             'Only transcribe from this point.')
    parser.add_argument('--end', '-e', type=parse_time_arg, default=None,
                        help='End time (seconds, MM:SS, or HH:MM:SS). '
                             'Only transcribe up to this point.')
    parser.add_argument('--test', action='store_true',
                        help='Test mode: only transcribe the first segment')

    args = parser.parse_args()

    # Validate input
    if not args.video.exists():
        print(f"ERROR: Video file not found: {args.video}")
        sys.exit(1)

    # Run service
    service = VideoTranscriptionService(
        language=args.language,
        model=args.model,
        segment_duration=args.segment_duration,
        clean_fillers=not args.no_clean,
        format_punctuation=args.format_punctuation,
        gemini_api_key=args.gemini_api_key,
        timestamp_mode=args.timestamps,
        test_mode=args.test
    )

    try:
        result = service.process(
            video_path=args.video,
            output_dir=args.output_dir,
            keep_temp=args.keep_temp,
            formats=args.format,
            start_time=args.start,
            end_time=args.end
        )

        if result['success']:
            sys.exit(0)
        else:
            sys.exit(1)

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"ERROR: {e}")
        raise


if __name__ == '__main__':
    main()
