#!/usr/bin/env python3
"""
models.py - Shared data structures and utilities for transcription pipeline.

Contains:
- TimestampedWord, TranscriptPhrase, SegmentResult, TranscriptionResult dataclasses
- JSON/TXT save utilities
- Timestamp formatting
"""

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List


@dataclass
class TimestampedWord:
    """A single word with timing information."""
    word: str
    start: float       # seconds (relative to segment)
    end: float         # seconds (relative to segment)
    confidence: float  # 0.0 - 1.0
    abs_start: float = 0.0  # absolute time from video start
    abs_end: float = 0.0    # absolute time from video start

    def to_dict(self) -> dict:
        return {
            'word': self.word,
            'start': round(self.start, 3),
            'end': round(self.end, 3),
            'confidence': round(self.confidence, 3),
            'abs_start': round(self.abs_start, 3),
            'abs_end': round(self.abs_end, 3)
        }


@dataclass
class TranscriptPhrase:
    """A phrase/sentence with timing."""
    text: str
    start: float
    end: float
    words: List[TimestampedWord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'text': self.text,
            'start': round(self.start, 3),
            'end': round(self.end, 3),
            'words': [w.to_dict() for w in self.words]
        }


@dataclass
class SegmentResult:
    """Transcription result for one audio segment."""
    segment_index: int
    segment_offset: float  # offset from video start
    phrases: List[TranscriptPhrase] = field(default_factory=list)
    raw_text: str = ""
    word_count: int = 0
    duration: float = 0.0


@dataclass
class TranscriptionResult:
    """Complete transcription result with timestamps."""
    source_path: str
    total_duration: float
    language: str
    model: str
    created_at: str
    segments: List[SegmentResult] = field(default_factory=list)

    def get_all_words(self) -> List[TimestampedWord]:
        """Get flat list of all words with absolute timestamps."""
        all_words = []
        for seg in self.segments:
            for phrase in seg.phrases:
                all_words.extend(phrase.words)
        return all_words

    def get_full_text(self) -> str:
        """Get complete transcript text."""
        return ' '.join(seg.raw_text for seg in self.segments)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'source': self.source_path,
            'duration': round(self.total_duration, 2),
            'language': self.language,
            'model': self.model,
            'created_at': self.created_at,
            'segments_count': len(self.segments),
            'total_words': sum(seg.word_count for seg in self.segments),
            'segments': [
                {
                    'index': seg.segment_index,
                    'offset': round(seg.segment_offset, 2),
                    'duration': round(seg.duration, 2),
                    'word_count': seg.word_count,
                    'text': seg.raw_text,
                    'phrases': [p.to_dict() for p in seg.phrases]
                }
                for seg in self.segments
            ]
        }


def save_transcription_json(result: TranscriptionResult, output_path: Path):
    """Save transcription to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)


def save_transcription_txt(result: TranscriptionResult, output_path: Path):
    """Save transcription with inline timestamps."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for seg in result.segments:
        for phrase in seg.phrases:
            timestamp = format_timestamp(phrase.start)
            lines.append(f"[{timestamp}] {phrase.text}")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
