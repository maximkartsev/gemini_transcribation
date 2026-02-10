#!/usr/bin/env python3
"""
gemini_transcribe.py - Gemini Flash based transcription with configurable timestamps.

Uses Google AI (Gemini) for audio transcription. Only requires GOOGLE_API_KEY from .env,
no GCP credentials needed.

Features:
- Configurable timestamp granularity: none, sentence, or word level
- Direct file upload (no GCS needed)
- Same output format as models.py dataclasses
- Uses gemini-2.5-flash by default (can be changed via --model)

Timestamp modes:
- 'none': Just transcript text, most reliable (~99% success), ~50 lines JSON
- 'sentence': Sentence-level timestamps, good reliability (~95%), ~200 lines JSON
- 'word': Word-level timestamps, less reliable (~70%), ~9000 lines JSON per 5-min
"""

import os
import json
import sys
import time
import re
from pathlib import Path
from typing import List, Optional
from datetime import datetime

# Load .env file for API keys
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / '.env')
except ImportError:
    pass

# Import data classes from models
from models import (
    TimestampedWord,
    TranscriptPhrase,
    SegmentResult,
    TranscriptionResult,
    save_transcription_json,
    save_transcription_txt,
    format_timestamp
)

# Try to import Google Generative AI
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

# Import retryable exception types
try:
    from google.api_core.exceptions import (
        InternalServerError,
        ServiceUnavailable,
        TooManyRequests,
        DeadlineExceeded,
    )
except ImportError:
    InternalServerError = None


# JSON Schemas for controlled generation (OpenAPI 3.0 subset)
# These enforce JSON structure at the API level for guaranteed valid output

SCHEMA_NO_TIMESTAMPS = {
    'type': 'OBJECT',
    'properties': {
        'transcript': {'type': 'STRING'}
    },
    'required': ['transcript']
}

SCHEMA_SENTENCE_TIMESTAMPS = {
    'type': 'OBJECT',
    'properties': {
        'transcript': {'type': 'STRING'},
        'sentences': {
            'type': 'ARRAY',
            'items': {
                'type': 'OBJECT',
                'properties': {
                    'text': {'type': 'STRING'},
                    'start': {'type': 'NUMBER'},
                    'end': {'type': 'NUMBER'}
                },
                'required': ['text', 'start', 'end']
            }
        }
    },
    'required': ['transcript', 'sentences']
}

SCHEMA_WORD_TIMESTAMPS = {
    'type': 'OBJECT',
    'properties': {
        'transcript': {'type': 'STRING'},
        'words': {
            'type': 'ARRAY',
            'items': {
                'type': 'OBJECT',
                'properties': {
                    'word': {'type': 'STRING'},
                    'start': {'type': 'NUMBER'},
                    'end': {'type': 'NUMBER'}
                },
                'required': ['word', 'start', 'end']
            }
        }
    },
    'required': ['transcript', 'words']
}

# Map timestamp modes to schemas
TIMESTAMP_SCHEMAS = {
    'none': SCHEMA_NO_TIMESTAMPS,
    'sentence': SCHEMA_SENTENCE_TIMESTAMPS,
    'word': SCHEMA_WORD_TIMESTAMPS,
}

# Simplified prompts - schema handles JSON structure enforcement
PROMPT_NO_TIMESTAMPS = """Transcribe this audio in the original language.
Include punctuation. Do not translate.
Omit all filler sounds and hesitations (uh, um, er, hmm, and similar sounds in any language) - do not include them in the transcript.
If a segment has no meaningful speech, respond with an empty transcript."""

PROMPT_SENTENCE_TIMESTAMPS = """Transcribe this audio with sentence-level timestamps.
Each sentence gets one timestamp entry with start and end times in seconds.
Include punctuation. Do not translate.
Omit all filler sounds and hesitations (uh, um, er, hmm, and similar sounds in any language) from the transcript.
If a segment has no meaningful speech, return empty sentences array."""

PROMPT_WORD_TIMESTAMPS = """Transcribe this audio with word-level timestamps.
Provide start and end time in seconds for EVERY word spoken.
Include punctuation in word fields. Do not translate.
Omit all filler sounds and hesitations (uh, um, er, hmm, and similar sounds in any language) from the transcript."""

# Map timestamp modes to prompts
TIMESTAMP_PROMPTS = {
    'none': PROMPT_NO_TIMESTAMPS,
    'sentence': PROMPT_SENTENCE_TIMESTAMPS,
    'word': PROMPT_WORD_TIMESTAMPS,
}


class GeminiTranscriber:
    """Gemini-based transcriber with configurable timestamp granularity."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = 'gemini-2.5-flash',
        language: str = 'uk-UA',
        request_timeout: int = 600,
        timestamp_mode: str = 'none'
    ):
        """
        Initialize Gemini transcriber.

        Args:
            api_key: Google AI API key (or set GOOGLE_API_KEY env var)
            model: Gemini model to use
            language: Language hint for transcription
            request_timeout: Timeout for generate_content in seconds (default: 600)
            timestamp_mode: Timestamp granularity - 'none' (default), 'sentence', or 'word'
        """
        if not GENAI_AVAILABLE:
            raise ImportError(
                "google-generativeai package not installed. "
                "Run: pip install google-generativeai"
            )

        self.api_key = api_key or os.environ.get('GOOGLE_API_KEY') or os.environ.get('GOOGLE_AI_API_KEY')
        if not self.api_key:
            raise ValueError(
                "API key required. Set GOOGLE_API_KEY in .env file "
                "or pass api_key parameter."
            )

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model)
        self.model_name = model
        self.language = language
        self.request_timeout = request_timeout

        # Validate and store timestamp mode
        if timestamp_mode not in TIMESTAMP_PROMPTS:
            raise ValueError(
                f"Invalid timestamp_mode '{timestamp_mode}'. "
                f"Must be one of: {list(TIMESTAMP_PROMPTS.keys())}"
            )
        self.timestamp_mode = timestamp_mode

    def transcribe_audio(
        self,
        audio_path: Path,
        segment_offset: float = 0.0,
        segment_index: int = 0,
        segment_duration: float = 0.0
    ) -> SegmentResult:
        """
        Transcribe a single audio file with word-level timestamps.

        Args:
            audio_path: Path to audio file
            segment_offset: Time offset for absolute timestamps
            segment_index: Segment number for tracking
            segment_duration: Duration of segment in seconds (for 'none' mode)

        Returns:
            SegmentResult with phrases and words
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        print(f"    Uploading {audio_path.name} to Gemini...")

        # Upload audio file to Gemini
        audio_file = genai.upload_file(str(audio_path))

        # Wait for file processing
        while audio_file.state.name == "PROCESSING":
            time.sleep(2)
            audio_file = genai.get_file(audio_file.name)

        if audio_file.state.name == "FAILED":
            raise RuntimeError(f"File processing failed: {audio_file.state.name}")

        print(f"    Transcribing with {self.model_name} (timestamps: {self.timestamp_mode})...")

        # Select prompt and schema based on timestamp mode
        prompt = TIMESTAMP_PROMPTS[self.timestamp_mode]
        schema = TIMESTAMP_SCHEMAS[self.timestamp_mode]

        # Generate transcription with retry logic for truncation and transient API errors
        max_retries = 5
        response = None
        finish_reason = None

        for attempt in range(max_retries):
            try:
                response = self.model.generate_content(
                    [prompt, audio_file],
                    generation_config=genai.GenerationConfig(
                        temperature=0.1,  # Low temperature for accuracy
                        response_mime_type="application/json",
                        response_schema=schema,  # Enforce JSON structure at API level
                        max_output_tokens=65536  # Prevent truncation for long transcripts
                    ),
                    request_options={"timeout": self.request_timeout}
                )
            except Exception as e:
                # Retry on transient API errors (500, 503, 429, timeout)
                retryable = InternalServerError is not None and isinstance(
                    e, (InternalServerError, ServiceUnavailable, TooManyRequests, DeadlineExceeded)
                )
                if retryable and attempt < max_retries - 1:
                    delay = 2 ** (attempt + 1)
                    print(f"    WARNING: API error ({type(e).__name__}), retrying in {delay}s ({attempt + 1}/{max_retries})...")
                    time.sleep(delay)
                    continue
                raise

            # Check finish reason
            finish_reason = None
            if response.candidates:
                finish_reason = response.candidates[0].finish_reason

            # If truncated (MAX_TOKENS) or blocked (SAFETY), retry or warn
            if finish_reason and hasattr(finish_reason, 'name') and finish_reason.name in ('MAX_TOKENS', 'LENGTH'):
                if attempt < max_retries - 1:
                    print(f"    WARNING: Response truncated (finish_reason={finish_reason.name}), retrying ({attempt + 1}/{max_retries})...")
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                else:
                    print(f"    ERROR: Response truncated after {max_retries} attempts")

            if finish_reason and hasattr(finish_reason, 'name') and finish_reason.name == 'SAFETY':
                print(f"    WARNING: Content blocked by safety filter")

            break  # Successful or final attempt

        # Parse response
        result = self._parse_response(response.text, segment_offset, segment_index, segment_duration)

        # Clean up uploaded file
        try:
            genai.delete_file(audio_file.name)
        except Exception:
            pass  # Ignore cleanup errors

        return result

    def _parse_response(
        self,
        response_text: str,
        segment_offset: float,
        segment_index: int,
        segment_duration: float = 0.0
    ) -> SegmentResult:
        """Parse Gemini response based on timestamp mode."""
        # Clean response text (remove markdown code blocks if present)
        text = response_text.strip()
        if text.startswith('```'):
            # Remove markdown code block
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            print(f"    WARNING: Failed to parse JSON response: {e}")
            print(f"    Response preview: {text[:200]}...")

            # Try to salvage transcript text from truncated JSON
            match = re.search(r'"transcript"\s*:\s*"([^"]*)', text)
            if match:
                salvaged_text = match.group(1)
                # Unescape JSON string escapes
                salvaged_text = salvaged_text.replace('\\n', '\n').replace('\\"', '"').replace('\\\\', '\\')
                print(f"    INFO: Salvaged {len(salvaged_text)} chars from truncated response")
                return SegmentResult(
                    segment_index=segment_index,
                    segment_offset=segment_offset,
                    phrases=[TranscriptPhrase(
                        text=salvaged_text,
                        start=segment_offset,
                        end=segment_offset + segment_duration,
                        words=[]
                    )],
                    raw_text=salvaged_text,
                    word_count=len(salvaged_text.split()),
                    duration=segment_duration
                )

            # Return empty result only if nothing salvageable
            print(f"    ERROR: Could not salvage any text from response")
            return SegmentResult(
                segment_index=segment_index,
                segment_offset=segment_offset,
                phrases=[],
                raw_text="",
                word_count=0,
                duration=0.0
            )

        # Parse based on timestamp mode
        if self.timestamp_mode == 'none':
            return self._parse_no_timestamps(data, segment_offset, segment_index, segment_duration)
        elif self.timestamp_mode == 'sentence':
            return self._parse_sentence_timestamps(data, segment_offset, segment_index, segment_duration)
        else:  # 'word' mode
            return self._parse_word_timestamps(data, segment_offset, segment_index, segment_duration)

    def _parse_no_timestamps(
        self,
        data: dict,
        segment_offset: float,
        segment_index: int,
        segment_duration: float = 0.0
    ) -> SegmentResult:
        """Parse response with no timestamps — split into ~1-minute phrases."""
        raw_text = data.get('transcript', '')

        phrases = []
        if raw_text and segment_duration > 0:
            # Split text into sentences
            sentences = re.split(r'(?<=[.!?])\s+', raw_text.strip())
            sentences = [s for s in sentences if s.strip()]

            if not sentences:
                sentences = [raw_text]

            # Calculate words per second for timing estimation
            total_words = sum(len(s.split()) for s in sentences)
            if total_words == 0:
                total_words = 1

            target_chunk_seconds = 60.0
            words_per_second = total_words / segment_duration
            target_words_per_chunk = max(1, int(target_chunk_seconds * words_per_second))

            # Group sentences into ~1-minute chunks
            chunks = []  # list of (text, word_count)
            current_sentences = []
            current_word_count = 0

            for sentence in sentences:
                sentence_words = len(sentence.split())
                current_sentences.append(sentence)
                current_word_count += sentence_words

                if current_word_count >= target_words_per_chunk:
                    chunks.append((' '.join(current_sentences), current_word_count))
                    current_sentences = []
                    current_word_count = 0

            # Don't leave a trailing chunk that's too small — merge with previous
            if current_sentences:
                if chunks and current_word_count < target_words_per_chunk * 0.3:
                    prev_text, prev_wc = chunks[-1]
                    chunks[-1] = (prev_text + ' ' + ' '.join(current_sentences),
                                  prev_wc + current_word_count)
                else:
                    chunks.append((' '.join(current_sentences), current_word_count))

            # Assign proportional timestamps to each chunk
            cumulative_words = 0
            for chunk_text, chunk_wc in chunks:
                chunk_start = segment_offset + (cumulative_words / total_words) * segment_duration
                cumulative_words += chunk_wc
                chunk_end = segment_offset + (cumulative_words / total_words) * segment_duration
                phrases.append(TranscriptPhrase(
                    text=chunk_text,
                    start=chunk_start,
                    end=chunk_end,
                    words=[]
                ))
        elif raw_text:
            # Fallback: no duration info, single phrase
            phrases.append(TranscriptPhrase(
                text=raw_text,
                start=segment_offset,
                end=segment_offset,
                words=[]
            ))

        word_count = len(raw_text.split()) if raw_text else 0

        return SegmentResult(
            segment_index=segment_index,
            segment_offset=segment_offset,
            phrases=phrases,
            raw_text=raw_text,
            word_count=word_count,
            duration=segment_duration
        )

    def _parse_sentence_timestamps(
        self,
        data: dict,
        segment_offset: float,
        segment_index: int,
        segment_duration: float = 0.0
    ) -> SegmentResult:
        """Parse response with sentence-level timestamps."""
        phrases = []
        max_end_time = 0.0
        total_words = 0

        for sent in data.get('sentences', []):
            text = sent.get('text', '')
            start_time = float(sent.get('start', 0))
            end_time = float(sent.get('end', start_time))

            phrase = TranscriptPhrase(
                text=text,
                start=start_time + segment_offset,
                end=end_time + segment_offset,
                words=[]  # No word-level data in sentence mode
            )
            phrases.append(phrase)
            max_end_time = max(max_end_time, end_time)
            total_words += len(text.split())

        # Get full transcript text
        raw_text = data.get('transcript', ' '.join(p.text for p in phrases))

        return SegmentResult(
            segment_index=segment_index,
            segment_offset=segment_offset,
            phrases=phrases,
            raw_text=raw_text,
            word_count=total_words,
            duration=max_end_time
        )

    def _parse_word_timestamps(
        self,
        data: dict,
        segment_offset: float,
        segment_index: int,
        segment_duration: float = 0.0
    ) -> SegmentResult:
        """Parse response with word-level timestamps (original behavior)."""
        # Extract words with timestamps
        words = []
        max_end_time = 0.0

        for w in data.get('words', []):
            start_time = float(w.get('start', 0))
            end_time = float(w.get('end', start_time + 0.1))

            word = TimestampedWord(
                word=w.get('word', ''),
                start=start_time,
                end=end_time,
                confidence=0.95,  # Gemini doesn't provide confidence
                abs_start=start_time + segment_offset,
                abs_end=end_time + segment_offset
            )
            words.append(word)
            max_end_time = max(max_end_time, end_time)

        # Create phrases from words (group by sentences/pauses)
        phrases = self._group_words_into_phrases(words, segment_offset)

        # Get full transcript text
        raw_text = data.get('transcript', ' '.join(w.word for w in words))

        return SegmentResult(
            segment_index=segment_index,
            segment_offset=segment_offset,
            phrases=phrases,
            raw_text=raw_text,
            word_count=len(words),
            duration=max_end_time
        )

    def _group_words_into_phrases(
        self,
        words: List[TimestampedWord],
        segment_offset: float
    ) -> List[TranscriptPhrase]:
        """Group words into phrases based on punctuation and pauses."""
        if not words:
            return []

        phrases = []
        current_words = []
        current_text_parts = []

        # Sentence-ending punctuation
        sentence_enders = {'.', '!', '?'}

        for i, word in enumerate(words):
            current_words.append(word)
            current_text_parts.append(word.word)

            # Check if this word ends a sentence
            ends_sentence = any(word.word.rstrip().endswith(p) for p in sentence_enders)

            # Check for pause (gap > 1 second to next word)
            has_pause = False
            if i < len(words) - 1:
                gap = words[i + 1].start - word.end
                has_pause = gap > 1.0

            # Create phrase if sentence ends or pause detected
            if ends_sentence or has_pause or i == len(words) - 1:
                if current_words:
                    phrase = TranscriptPhrase(
                        text=' '.join(current_text_parts),
                        start=current_words[0].abs_start,
                        end=current_words[-1].abs_end,
                        words=current_words.copy()
                    )
                    phrases.append(phrase)
                    current_words = []
                    current_text_parts = []

        return phrases

    def transcribe_segments(
        self,
        segments: list,  # List[SegmentInfo] from video_processor
        progress_callback=None
    ) -> TranscriptionResult:
        """
        Transcribe multiple audio segments and merge results.

        Args:
            segments: List of SegmentInfo from video_processor
            progress_callback: Optional callback(current, total, segment_name)

        Returns:
            TranscriptionResult with all segments merged
        """
        results = []
        total = len(segments)

        for i, seg in enumerate(segments):
            if progress_callback:
                progress_callback(i + 1, total, seg.path.name)

            result = self.transcribe_audio(
                seg.path,
                segment_offset=seg.start_offset,
                segment_index=seg.index,
                segment_duration=seg.duration
            )
            results.append(result)

        # Calculate total duration
        total_duration = sum(seg.duration for seg in segments)

        return TranscriptionResult(
            source_path=str(segments[0].path.parent) if segments else "",
            total_duration=total_duration,
            language=self.language,
            model=self.model_name,
            created_at=datetime.now().isoformat(),
            segments=results
        )


def main():
    """Test the Gemini transcriber."""
    import argparse

    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(description='Gemini Transcription')
    parser.add_argument('audio', type=Path, help='Audio file to transcribe')
    parser.add_argument('--output', '-o', type=Path, help='Output JSON path')
    parser.add_argument('--language', '-l', default='uk-UA', help='Language code')
    parser.add_argument('--model', '-m', default='gemini-2.5-flash', help='Gemini model')
    parser.add_argument('--timestamps', '-t',
                        choices=['none', 'sentence', 'word'],
                        default='none',
                        help='Timestamp granularity: none (default, most reliable), '
                             'sentence (good for subtitles), word (detailed but less reliable)')

    args = parser.parse_args()

    print("=" * 60)
    print("GEMINI TRANSCRIPTION")
    print("=" * 60)

    transcriber = GeminiTranscriber(
        language=args.language,
        model=args.model,
        timestamp_mode=args.timestamps
    )

    print(f"Input: {args.audio}")
    print(f"Language: {args.language}")
    print(f"Model: {args.model}")
    print(f"Timestamps: {args.timestamps}")

    # Transcribe single file
    result = transcriber.transcribe_audio(args.audio)

    print(f"\nResults:")
    print(f"  Words: {result.word_count}")
    print(f"  Phrases: {len(result.phrases)}")
    print(f"  Duration: {result.duration:.1f}s")

    # Save output
    if args.output:
        output_path = args.output
    else:
        output_path = args.audio.with_suffix('.timestamps.json')

    # Create minimal result for saving
    single_result = TranscriptionResult(
        source_path=str(args.audio),
        total_duration=result.duration,
        language=args.language,
        model=args.model,
        created_at=datetime.now().isoformat(),
        segments=[result]
    )

    save_transcription_json(single_result, output_path)
    print(f"\nSaved: {output_path}")

    # Show sample output based on timestamp mode
    if args.timestamps == 'word' and result.phrases and result.phrases[0].words:
        print(f"\nSample (first 5 words):")
        for phrase in result.phrases[:1]:
            for word in phrase.words[:5]:
                print(f"  [{word.start:.2f}s - {word.end:.2f}s] {word.word}")
    elif result.phrases:
        print(f"\nSample (first 3 phrases):")
        for phrase in result.phrases[:3]:
            timestamp = f"[{phrase.start:.1f}s - {phrase.end:.1f}s]" if phrase.end > phrase.start else ""
            text_preview = phrase.text[:80] + "..." if len(phrase.text) > 80 else phrase.text
            print(f"  {timestamp} {text_preview}")


if __name__ == '__main__':
    main()
