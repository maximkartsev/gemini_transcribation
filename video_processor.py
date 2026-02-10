#!/usr/bin/env python3
"""
video_processor.py - FFmpeg wrapper for video/audio processing.

Handles:
- Audio extraction from video files
- Conversion to mono channel
- Segmentation into 59-minute parts
- Duration detection

Requires FFmpeg to be installed and available in PATH.
"""

import argparse
import subprocess
import json
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
import tempfile


def parse_time_arg(value: str) -> float:
    """
    Parse a time string into seconds.

    Accepts:
        "120" or "120.5" -> pure seconds
        "2:00" -> MM:SS
        "0:02:00" -> HH:MM:SS

    Returns:
        float seconds

    Raises:
        argparse.ArgumentTypeError on invalid input
    """
    value = value.strip()
    parts = value.split(':')
    try:
        if len(parts) == 1:
            result = float(parts[0])
        elif len(parts) == 2:
            minutes, seconds = float(parts[0]), float(parts[1])
            result = minutes * 60 + seconds
        elif len(parts) == 3:
            hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
            result = hours * 3600 + minutes * 60 + seconds
        else:
            raise ValueError("too many colons")
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid time format '{value}'. Use seconds (120), MM:SS (2:00), or HH:MM:SS (0:02:00)"
        ) from e

    if result < 0:
        raise argparse.ArgumentTypeError(f"Time must be non-negative, got {result}")
    return result


def format_seconds(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


@dataclass
class SegmentInfo:
    """Information about an audio segment."""
    path: Path
    start_offset: float  # seconds from original video start
    duration: float      # segment duration in seconds
    index: int           # segment number (0-based)


class VideoProcessor:
    """FFmpeg wrapper for video/audio processing."""

    # Default segment duration: 59 minutes (under Google's limits)
    DEFAULT_SEGMENT_DURATION = 59 * 60  # 3540 seconds

    def __init__(self, ffmpeg_path: str = None, ffprobe_path: str = None):
        """
        Initialize VideoProcessor.

        Args:
            ffmpeg_path: Path to ffmpeg executable (auto-detected if None)
            ffprobe_path: Path to ffprobe executable (auto-detected if None)
        """
        self.ffmpeg_path = ffmpeg_path or self._find_executable('ffmpeg')
        self.ffprobe_path = ffprobe_path or self._find_executable('ffprobe')

        if not self.ffmpeg_path:
            raise RuntimeError(
                "FFmpeg not found. Install it:\n"
                "  Windows: winget install FFmpeg\n"
                "  Or download from https://ffmpeg.org/download.html"
            )

    def _find_executable(self, name: str) -> Optional[str]:
        """Find executable in PATH."""
        path = shutil.which(name)
        if path:
            return path
        # Try common Windows locations
        for loc in [
            f"C:\\ffmpeg\\bin\\{name}.exe",
            f"C:\\Program Files\\ffmpeg\\bin\\{name}.exe",
        ]:
            if Path(loc).exists():
                return loc
        return None

    def _run_ffmpeg(self, args: List[str], check: bool = True) -> subprocess.CompletedProcess:
        """Run ffmpeg command."""
        cmd = [self.ffmpeg_path] + args
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=check,
            encoding='utf-8',
            errors='replace'
        )

    def _run_ffprobe(self, args: List[str]) -> subprocess.CompletedProcess:
        """Run ffprobe command."""
        if not self.ffprobe_path:
            raise RuntimeError("ffprobe not found")
        cmd = [self.ffprobe_path] + args
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            encoding='utf-8',
            errors='replace'
        )

    def get_duration(self, media_path: Path) -> float:
        """
        Get duration of media file in seconds.

        Args:
            media_path: Path to video or audio file

        Returns:
            Duration in seconds
        """
        media_path = Path(media_path)
        if not media_path.exists():
            raise FileNotFoundError(f"File not found: {media_path}")

        result = self._run_ffprobe([
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'json',
            str(media_path)
        ])

        data = json.loads(result.stdout)
        return float(data['format']['duration'])

    def extract_audio(
        self,
        video_path: Path,
        output_path: Path = None,
        audio_format: str = 'wav',
        start_time: float = None,
        end_time: float = None
    ) -> Path:
        """
        Extract audio track from video file.

        Args:
            video_path: Path to input video
            output_path: Path for output audio (auto-generated if None)
            audio_format: Output format ('wav', 'mp3', etc.)
            start_time: Start time in seconds (trim from this point)
            end_time: End time in seconds (trim up to this point)

        Returns:
            Path to extracted audio file
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        if start_time is not None and end_time is not None and end_time <= start_time:
            raise ValueError(f"--end ({end_time}s) must be greater than --start ({start_time}s)")

        if output_path is None:
            output_path = video_path.with_suffix(f'.{audio_format}')
        output_path = Path(output_path)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        args = []

        # -ss before -i for fast input seeking
        if start_time is not None:
            args.extend(['-ss', str(start_time)])

        args.extend([
            '-i', str(video_path),
            '-vn',  # No video
            '-y',   # Overwrite
        ])

        # -t after -i to limit duration
        if end_time is not None:
            duration = end_time - (start_time or 0.0)
            args.extend(['-t', str(duration)])

        if audio_format == 'wav':
            args.extend(['-acodec', 'pcm_s16le'])  # 16-bit PCM
        elif audio_format == 'mp3':
            args.extend(['-acodec', 'libmp3lame', '-q:a', '2'])

        args.append(str(output_path))

        self._run_ffmpeg(args)
        return output_path

    def convert_to_mono(
        self,
        audio_path: Path,
        output_path: Path = None,
        sample_rate: int = 16000
    ) -> Path:
        """
        Convert audio to mono channel with specified sample rate.

        Args:
            audio_path: Path to input audio
            output_path: Path for output (auto-generated if None)
            sample_rate: Target sample rate (16000 Hz optimal for speech)

        Returns:
            Path to converted audio file
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        if output_path is None:
            stem = audio_path.stem
            if not stem.endswith('_mono'):
                stem = f"{stem}_mono"
            output_path = audio_path.with_name(f"{stem}{audio_path.suffix}")
        output_path = Path(output_path)

        args = [
            '-i', str(audio_path),
            '-ac', '1',              # Mono
            '-ar', str(sample_rate), # Sample rate
            '-y',                    # Overwrite
            str(output_path)
        ]

        self._run_ffmpeg(args)
        return output_path

    def segment_audio(
        self,
        audio_path: Path,
        output_dir: Path = None,
        segment_duration: int = None,
        output_format: str = None,
        start_offset_base: float = 0.0
    ) -> List[SegmentInfo]:
        """
        Split audio into segments of specified duration.

        Args:
            audio_path: Path to input audio
            output_dir: Directory for output segments (temp dir if None)
            segment_duration: Duration per segment in seconds (default: 59 min)
            output_format: Output format (default: same as input)
            start_offset_base: Base offset added to all segment start_offset values,
                               so timestamps reference original video time when trimming

        Returns:
            List of SegmentInfo with paths and timing
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        segment_duration = segment_duration or self.DEFAULT_SEGMENT_DURATION
        output_format = output_format or audio_path.suffix.lstrip('.')

        if output_dir is None:
            output_dir = audio_path.parent / f"{audio_path.stem}_segments"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get total duration
        total_duration = self.get_duration(audio_path)

        # Calculate number of segments needed
        num_segments = int((total_duration + segment_duration - 1) // segment_duration)

        if num_segments <= 1:
            # No segmentation needed
            return [SegmentInfo(
                path=audio_path,
                start_offset=start_offset_base,
                duration=total_duration,
                index=0
            )]

        segments = []
        for i in range(num_segments):
            start_time = i * segment_duration
            actual_duration = min(segment_duration, total_duration - start_time)

            segment_path = output_dir / f"{audio_path.stem}_part{i:03d}.{output_format}"

            args = [
                '-i', str(audio_path),
                '-ss', str(start_time),
                '-t', str(actual_duration),
                '-c', 'copy',  # Stream copy (fast, no re-encoding)
                '-y',
                str(segment_path)
            ]

            self._run_ffmpeg(args)

            segments.append(SegmentInfo(
                path=segment_path,
                start_offset=start_time + start_offset_base,
                duration=actual_duration,
                index=i
            ))

        return segments

    def process_video_for_transcription(
        self,
        video_path: Path,
        output_dir: Path = None,
        segment_duration: int = None,
        start_time: float = None,
        end_time: float = None
    ) -> List[SegmentInfo]:
        """
        Full pipeline: extract audio, convert to mono, segment.

        Args:
            video_path: Path to input video
            output_dir: Directory for output files
            segment_duration: Duration per segment in seconds
            start_time: Start time in seconds (trim from this point)
            end_time: End time in seconds (trim up to this point)

        Returns:
            List of SegmentInfo ready for transcription
        """
        video_path = Path(video_path)
        if output_dir is None:
            output_dir = video_path.parent / f"{video_path.stem}_audio"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Processing: {video_path.name}")
        if start_time is not None or end_time is not None:
            start_str = format_seconds(start_time) if start_time is not None else "0:00"
            end_str = format_seconds(end_time) if end_time is not None else "EOF"
            print(f"  Time range: {start_str} - {end_str}")

        # Step 1: Extract audio
        print("  [1/3] Extracting audio...")
        audio_path = self.extract_audio(
            video_path,
            output_dir / f"{video_path.stem}.wav",
            start_time=start_time,
            end_time=end_time
        )

        # Step 2: Convert to mono
        print("  [2/3] Converting to mono 16kHz...")
        mono_path = self.convert_to_mono(
            audio_path,
            output_dir / f"{video_path.stem}_mono.wav"
        )

        # Step 3: Segment if needed
        start_offset_base = start_time or 0.0
        print("  [3/3] Segmenting audio...")
        segments = self.segment_audio(
            mono_path,
            output_dir / "segments",
            segment_duration,
            start_offset_base=start_offset_base
        )

        print(f"  Done: {len(segments)} segment(s)")
        return segments


def main():
    """Test the video processor."""
    import sys

    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(description='Video/Audio Processor')
    parser.add_argument('input', type=Path, help='Input video or audio file')
    parser.add_argument('--output-dir', '-o', type=Path, help='Output directory')
    parser.add_argument('--duration', action='store_true', help='Show duration only')
    parser.add_argument('--extract', action='store_true', help='Extract audio only')
    parser.add_argument('--segment', action='store_true', help='Segment audio')
    parser.add_argument('--segment-duration', type=int, default=3540,
                        help='Segment duration in seconds (default: 3540 = 59 min)')
    parser.add_argument('--start', '-s', type=parse_time_arg, default=None,
                        help='Start time (seconds, MM:SS, or HH:MM:SS)')
    parser.add_argument('--end', '-e', type=parse_time_arg, default=None,
                        help='End time (seconds, MM:SS, or HH:MM:SS)')

    args = parser.parse_args()

    processor = VideoProcessor()

    if args.duration:
        duration = processor.get_duration(args.input)
        minutes = int(duration // 60)
        seconds = int(duration % 60)
        print(f"Duration: {duration:.1f}s ({minutes}m {seconds}s)")

    elif args.extract:
        output = processor.extract_audio(
            args.input,
            start_time=args.start,
            end_time=args.end
        )
        print(f"Extracted: {output}")

    elif args.segment:
        segments = processor.segment_audio(
            args.input,
            args.output_dir,
            args.segment_duration,
            start_offset_base=args.start or 0.0
        )
        print(f"Created {len(segments)} segments:")
        for seg in segments:
            print(f"  [{seg.index}] {seg.path.name} "
                  f"(offset: {seg.start_offset:.1f}s, duration: {seg.duration:.1f}s)")

    else:
        # Full pipeline
        segments = processor.process_video_for_transcription(
            args.input,
            args.output_dir,
            args.segment_duration,
            start_time=args.start,
            end_time=args.end
        )
        print(f"\nReady for transcription: {len(segments)} segment(s)")
        for seg in segments:
            print(f"  {seg.path}")


if __name__ == '__main__':
    main()
