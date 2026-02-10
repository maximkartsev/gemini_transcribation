#!/usr/bin/env python3
"""
punctuation_formatter.py - LLM-based punctuation improvement for transcripts.

Takes timestamped transcription and improves punctuation/formatting
while preserving word-level timestamps.

Uses Google Gemini API. Supports multiple languages (default: Ukrainian).
"""

import os
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass
from copy import deepcopy

# Load .env file for API keys
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / '.env')
except ImportError:
    pass

# Import from models
from models import (
    TimestampedWord,
    TranscriptPhrase,
    SegmentResult,
    TranscriptionResult,
    format_timestamp
)

# Try to import Google Generative AI
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


PUNCTUATION_PROMPT = """You are a transcript editor for {language_name} language lectures.

TASK: Fix punctuation in the transcript text while keeping ALL words unchanged.

RULES:
1. Do NOT remove or add words — only fix punctuation marks
2. Add periods at the end of sentences
3. Add commas where needed (enumerations, introductory words, parenthetical phrases)
4. Fix capitalization after periods
5. Split the text into paragraphs by meaning (use double newlines)
6. Keep all words in their EXACT order
7. Long sentences may be split into shorter ones if it improves readability

RESPONSE FORMAT:
Return ONLY the corrected text, without comments or explanations.

TEXT TO CORRECT:
{text}"""

# Language name mapping
LANGUAGE_NAMES = {
    'uk': 'Ukrainian',
    'ru': 'Russian',
    'en': 'English',
}


@dataclass
class FormattingResult:
    """Result of punctuation formatting."""
    original_text: str
    formatted_text: str
    paragraphs: List[str]
    success: bool
    error: Optional[str] = None


class PunctuationFormatter:
    """Improves punctuation in transcripts using LLM."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash",
        language: str = 'uk-UA'
    ):
        """
        Initialize formatter.

        Args:
            api_key: Google AI API key (or set GOOGLE_AI_API_KEY env var)
            model: Gemini model to use
            language: Language code (e.g. 'uk-UA', 'ru-RU', 'en-US')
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
        lang_base = language.split('-')[0].lower()
        self.language_name = LANGUAGE_NAMES.get(lang_base, language)

    def format_text(self, text: str) -> FormattingResult:
        """
        Improve punctuation in plain text.

        Args:
            text: Raw transcript text

        Returns:
            FormattingResult with formatted text
        """
        try:
            prompt = PUNCTUATION_PROMPT.format(language_name=self.language_name, text=text)
            response = self.model.generate_content(prompt)

            formatted = response.text.strip()
            paragraphs = [p.strip() for p in formatted.split('\n\n') if p.strip()]

            return FormattingResult(
                original_text=text,
                formatted_text=formatted,
                paragraphs=paragraphs,
                success=True
            )
        except Exception as e:
            return FormattingResult(
                original_text=text,
                formatted_text=text,
                paragraphs=[text],
                success=False,
                error=str(e)
            )

    def format_transcription(
        self,
        result: TranscriptionResult,
        chunk_size: int = 2000
    ) -> TranscriptionResult:
        """
        Format entire transcription with improved punctuation.

        Processes text in chunks to stay within API limits,
        then reconstructs timestamps.

        Args:
            result: Original transcription result
            chunk_size: Max characters per API call

        Returns:
            New TranscriptionResult with improved punctuation
        """
        # Deep copy to avoid modifying original
        formatted_result = deepcopy(result)

        for seg in formatted_result.segments:
            self._format_segment(seg, chunk_size)

        return formatted_result

    def _format_segment(self, segment: SegmentResult, chunk_size: int):
        """Format a single segment phrase-by-phrase to preserve timestamps."""
        if not segment.phrases:
            return

        new_phrases = []

        # Process phrases in batches for efficiency (combine short phrases)
        batch_text = []
        batch_phrases = []
        batch_size = 0

        for phrase in segment.phrases:
            # Add phrase to current batch
            batch_text.append(phrase.text)
            batch_phrases.append(phrase)
            batch_size += len(phrase.text) + 1

            # Process batch when it reaches chunk_size
            if batch_size >= chunk_size:
                formatted = self._format_batch(batch_text, batch_phrases)
                new_phrases.extend(formatted)
                batch_text = []
                batch_phrases = []
                batch_size = 0

        # Process remaining phrases
        if batch_phrases:
            formatted = self._format_batch(batch_text, batch_phrases)
            new_phrases.extend(formatted)

        segment.phrases = new_phrases
        segment.raw_text = '\n\n'.join(p.text for p in new_phrases)
        segment.word_count = sum(len(p.words) for p in new_phrases)

    def _format_batch(
        self,
        texts: List[str],
        phrases: List[TranscriptPhrase]
    ) -> List[TranscriptPhrase]:
        """Format a batch of phrases while preserving their timestamps."""
        if not phrases:
            return []

        # Combine texts for single API call
        combined_text = ' '.join(texts)

        # Format with LLM
        format_result = self.format_text(combined_text)
        formatted_text = format_result.formatted_text

        # Split formatted text back into paragraphs
        paragraphs = [p.strip() for p in formatted_text.split('\n\n') if p.strip()]

        # If we got more paragraphs than input phrases, redistribute
        # If fewer, combine some phrases
        new_phrases = []

        if len(paragraphs) == 0:
            # Fallback: keep original phrases with original text
            return phrases

        if len(paragraphs) == len(phrases):
            # Perfect match - assign each paragraph to its phrase
            for para, orig_phrase in zip(paragraphs, phrases):
                new_phrase = TranscriptPhrase(
                    text=para,
                    start=orig_phrase.start,
                    end=orig_phrase.end,
                    words=orig_phrase.words
                )
                new_phrases.append(new_phrase)
        else:
            # Distribute paragraphs proportionally across original timestamps
            total_duration = phrases[-1].end - phrases[0].start
            if total_duration <= 0:
                total_duration = 1.0

            para_duration = total_duration / len(paragraphs)
            base_time = phrases[0].start

            for i, para in enumerate(paragraphs):
                # Calculate proportional timestamp
                start_time = base_time + (i * para_duration)
                end_time = base_time + ((i + 1) * para_duration)

                # Find closest original phrase for words
                closest_phrase = self._find_closest_phrase(start_time, phrases)

                new_phrase = TranscriptPhrase(
                    text=para,
                    start=start_time,
                    end=end_time,
                    words=closest_phrase.words if closest_phrase else []
                )
                new_phrases.append(new_phrase)

        return new_phrases

    def _find_closest_phrase(
        self,
        target_time: float,
        phrases: List[TranscriptPhrase]
    ) -> Optional[TranscriptPhrase]:
        """Find the phrase closest to the target time."""
        if not phrases:
            return None

        closest = phrases[0]
        min_diff = abs(closest.start - target_time)

        for phrase in phrases[1:]:
            diff = abs(phrase.start - target_time)
            if diff < min_diff:
                min_diff = diff
                closest = phrase

        return closest

    def _split_into_chunks(
        self,
        phrases: List[TranscriptPhrase],
        chunk_size: int
    ) -> List[str]:
        """Split phrases into chunks for processing."""
        chunks = []
        current_chunk = []
        current_size = 0

        for phrase in phrases:
            phrase_text = phrase.text
            if current_size + len(phrase_text) > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_size = 0

            current_chunk.append(phrase_text)
            current_size += len(phrase_text) + 1

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _rebuild_phrases_with_timestamps(
        self,
        formatted_text: str,
        original_words: List[TimestampedWord]
    ) -> List[TranscriptPhrase]:
        """
        Rebuild phrases from formatted text while preserving timestamps.

        This is the key algorithm - we match words from formatted text
        back to original timestamped words.
        """
        # Split formatted text into paragraphs (phrases)
        paragraphs = [p.strip() for p in formatted_text.split('\n\n') if p.strip()]

        # If no paragraph breaks, split by sentences
        if len(paragraphs) == 1:
            paragraphs = self._split_into_sentences(formatted_text)

        new_phrases = []
        word_index = 0

        for para in paragraphs:
            # Extract words from paragraph (removing punctuation for matching)
            para_words = self._extract_words(para)

            phrase_words = []
            for para_word in para_words:
                # Find matching original word
                matched_word = self._find_matching_word(
                    para_word, original_words, word_index
                )

                if matched_word:
                    # Create new word with original timing but possibly updated text
                    new_word = TimestampedWord(
                        word=self._get_word_with_punctuation(para_word, para),
                        start=matched_word.start,
                        end=matched_word.end,
                        confidence=matched_word.confidence,
                        abs_start=matched_word.abs_start,
                        abs_end=matched_word.abs_end
                    )
                    phrase_words.append(new_word)
                    word_index += 1

            if phrase_words:
                new_phrase = TranscriptPhrase(
                    text=para,
                    start=phrase_words[0].abs_start,
                    end=phrase_words[-1].abs_end,
                    words=phrase_words
                )
                new_phrases.append(new_phrase)

        return new_phrases if new_phrases else self._create_fallback_phrases(
            formatted_text, original_words
        )

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _extract_words(self, text: str) -> List[str]:
        """Extract words from text, removing punctuation."""
        # Remove punctuation but keep word structure
        words = re.findall(r'[\w\-]+', text, re.UNICODE)
        return words

    def _normalize_word(self, word: str) -> str:
        """Normalize word for comparison."""
        return re.sub(r'[^\w]', '', word.lower())

    def _find_matching_word(
        self,
        target_word: str,
        original_words: List[TimestampedWord],
        start_index: int
    ) -> Optional[TimestampedWord]:
        """Find matching original word starting from index."""
        target_norm = self._normalize_word(target_word)

        # Look forward from start_index
        for i in range(start_index, min(start_index + 10, len(original_words))):
            orig_norm = self._normalize_word(original_words[i].word)
            if orig_norm == target_norm or self._words_similar(orig_norm, target_norm):
                return original_words[i]

        return None

    def _words_similar(self, word1: str, word2: str) -> bool:
        """Check if words are similar enough (handles minor variations)."""
        if not word1 or not word2:
            return False

        # Check if one is prefix of other (handles cut-off words)
        if word1.startswith(word2) or word2.startswith(word1):
            return len(min(word1, word2, key=len)) >= 3

        return False

    def _get_word_with_punctuation(self, word: str, text: str) -> str:
        """Get word as it appears in text with punctuation."""
        # Find word in text with surrounding punctuation
        pattern = re.compile(
            rf'\b{re.escape(word)}[.,!?;:»«"\']*',
            re.IGNORECASE | re.UNICODE
        )
        match = pattern.search(text)
        return match.group() if match else word

    def _create_fallback_phrases(
        self,
        formatted_text: str,
        original_words: List[TimestampedWord]
    ) -> List[TranscriptPhrase]:
        """Create phrases as fallback when matching fails."""
        # Just create one phrase with all words
        return [TranscriptPhrase(
            text=formatted_text,
            start=original_words[0].abs_start if original_words else 0.0,
            end=original_words[-1].abs_end if original_words else 0.0,
            words=original_words
        )]


def format_transcript_file(
    input_json: Path,
    output_json: Path = None,
    output_txt: Path = None,
    api_key: str = None
) -> dict:
    """
    Format an existing transcript JSON file.

    Args:
        input_json: Path to timestamps JSON file
        output_json: Output JSON path (default: adds _formatted suffix)
        output_txt: Output TXT path (default: adds _formatted suffix)
        api_key: Google AI API key

    Returns:
        Dict with results
    """
    input_json = Path(input_json)

    if output_json is None:
        output_json = input_json.with_stem(input_json.stem + '_formatted')
    if output_txt is None:
        output_txt = input_json.with_suffix('.txt').with_stem(
            input_json.stem.replace('_timestamps', '') + '_formatted'
        )

    # Load existing transcription
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Reconstruct TranscriptionResult
    result = _dict_to_transcription_result(data)

    # Format
    formatter = PunctuationFormatter(api_key=api_key)
    formatted = formatter.format_transcription(result)

    # Save JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(formatted.to_dict(), f, ensure_ascii=False, indent=2)

    # Save formatted TXT
    lines = []
    for seg in formatted.segments:
        for phrase in seg.phrases:
            timestamp = format_timestamp(phrase.start)
            lines.append(f"[{timestamp}] {phrase.text}")
            lines.append('')  # Empty line between paragraphs

    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    return {
        'success': True,
        'input': str(input_json),
        'output_json': str(output_json),
        'output_txt': str(output_txt)
    }


def _dict_to_transcription_result(data: dict) -> TranscriptionResult:
    """Convert dict back to TranscriptionResult."""
    from datetime import datetime

    segments = []
    for seg_data in data.get('segments', []):
        phrases = []
        for phrase_data in seg_data.get('phrases', []):
            words = []
            for word_data in phrase_data.get('words', []):
                word = TimestampedWord(
                    word=word_data['word'],
                    start=word_data['start'],
                    end=word_data['end'],
                    confidence=word_data.get('confidence', 1.0),
                    abs_start=word_data.get('abs_start', word_data['start']),
                    abs_end=word_data.get('abs_end', word_data['end'])
                )
                words.append(word)

            phrase = TranscriptPhrase(
                text=phrase_data['text'],
                start=phrase_data['start'],
                end=phrase_data['end'],
                words=words
            )
            phrases.append(phrase)

        segment = SegmentResult(
            segment_index=seg_data['index'],
            segment_offset=seg_data['offset'],
            phrases=phrases,
            raw_text=seg_data.get('text', ''),
            word_count=seg_data.get('word_count', 0),
            duration=seg_data.get('duration', 0.0)
        )
        segments.append(segment)

    return TranscriptionResult(
        source_path=data.get('source', ''),
        total_duration=data.get('duration', 0.0),
        language=data.get('language', 'uk-UA'),
        model=data.get('model', 'gemini-2.5-flash'),
        created_at=data.get('created_at', datetime.now().isoformat()),
        segments=segments
    )


def main():
    """CLI entry point."""
    import argparse

    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(
        description='Improve punctuation in transcript files'
    )
    parser.add_argument('input', type=Path, help='Input JSON timestamps file')
    parser.add_argument('--output-json', '-j', type=Path, help='Output JSON path')
    parser.add_argument('--output-txt', '-t', type=Path, help='Output TXT path')
    parser.add_argument('--api-key', help='Google AI API key')

    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: File not found: {args.input}")
        sys.exit(1)

    print("=" * 60)
    print("PUNCTUATION FORMATTER")
    print("=" * 60)
    print(f"Input: {args.input}")

    try:
        result = format_transcript_file(
            args.input,
            args.output_json,
            args.output_txt,
            args.api_key
        )

        print(f"\nOutput JSON: {result['output_json']}")
        print(f"Output TXT: {result['output_txt']}")
        print("\nDone!")

    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
