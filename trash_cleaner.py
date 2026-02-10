#!/usr/bin/env python3
"""
trash_cleaner.py - Remove filler words while preserving timestamps.

Multi-language support for speech patterns:
- Hesitation sounds (language-specific: е-е, э-э, uh, um, etc.)
- Filler words (language-specific: ну, от, like, basically, etc.)
- Stutters: "конне... коннектор" -> "коннектор"

Supported languages: Ukrainian (uk), Russian (ru), English (en).
Default language: uk-UA.

Key principle: Timestamps of remaining words stay unchanged.
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional
from copy import deepcopy

# Import from models
from models import (
    TimestampedWord,
    TranscriptPhrase,
    SegmentResult,
    TranscriptionResult
)


@dataclass
class CleaningStats:
    """Statistics about the cleaning process."""
    original_word_count: int = 0
    cleaned_word_count: int = 0
    removed_count: int = 0
    removed_by_type: Dict[str, int] = field(default_factory=dict)
    stutters_fixed: int = 0

    def to_dict(self) -> dict:
        return {
            'original_words': self.original_word_count,
            'cleaned_words': self.cleaned_word_count,
            'removed_count': self.removed_count,
            'removed_percentage': round(
                (self.removed_count / self.original_word_count * 100)
                if self.original_word_count > 0 else 0, 1
            ),
            'removed_by_type': self.removed_by_type,
            'stutters_fixed': self.stutters_fixed
        }


@dataclass
class CleanedTranscription:
    """Transcription result after cleaning."""
    result: TranscriptionResult
    stats: CleaningStats
    raw_result: TranscriptionResult  # Original before cleaning


class TrashCleaner:
    """Remove filler words and fix stutters while preserving timestamps."""

    # Per-language filler word dictionaries
    LANGUAGE_FILLERS = {
        'uk': {
            'hesitation_patterns': {
                r'^е+$',           # е, ее
                r'^е-е+$',         # е-е
                r'^ем+$',          # ем
                r'^м+$',           # м, мм, ммм
                r'^м-м+$',         # м-м
                r'^а+$',           # а, аа
                r'^ам+$',          # ам
            },
            'filler_words': {
                'ну', 'от', 'це', 'так', 'значить',
                'типу', 'коротше', 'власне', 'взагалі',
            },
            'compound_fillers': {
                'як би', 'так би мовити', 'в загальному',
                'ну от', 'тобто',
            },
            'preserve_contexts': {
                'так...', 'значить...', 'ну,',
            },
        },
        'ru': {
            'hesitation_patterns': {
                r'^э+$', r'^э-э+$', r'^эм+$',
                r'^м+$', r'^м-м+$', r'^а+$', r'^ам+$',
            },
            'filler_words': {
                'ну', 'вот', 'это', 'так', 'значит',
                'типа', 'короче', 'собственно', 'вообще',
            },
            'compound_fillers': {
                'как бы', 'так сказать', 'в общем',
                'ну вот', 'то есть',
            },
            'preserve_contexts': {
                'так...', 'значит...', 'ну,',
            },
        },
        'en': {
            'hesitation_patterns': {
                r'^u+h+$', r'^u+m+$', r'^e+r+$',
                r'^h+m+$', r'^a+h+$',
            },
            'filler_words': {
                'like', 'basically', 'literally', 'actually',
                'right', 'okay', 'so', 'well', 'anyway',
            },
            'compound_fillers': {
                'you know', 'i mean', 'sort of', 'kind of',
            },
            'preserve_contexts': set(),
        },
    }

    def __init__(
        self,
        remove_hesitations: bool = True,
        remove_fillers: bool = True,
        fix_stutters: bool = True,
        custom_fillers: Set[str] = None,
        language: str = 'uk-UA'
    ):
        """
        Initialize cleaner.

        Args:
            remove_hesitations: Remove hesitation sounds
            remove_fillers: Remove filler words
            fix_stutters: Fix stutter patterns (e.g. partial word + full word)
            custom_fillers: Additional filler words to remove
            language: Language code (e.g. 'uk-UA', 'ru-RU', 'en-US')
        """
        self.remove_hesitations = remove_hesitations
        self.remove_fillers = remove_fillers
        self.fix_stutters = fix_stutters
        self.language = language

        # Extract base language code and look up filler dictionary
        lang_base = language.split('-')[0].lower()
        lang_data = self.LANGUAGE_FILLERS.get(lang_base, self.LANGUAGE_FILLERS['uk'])

        # Compile hesitation patterns
        self.hesitation_patterns = [
            re.compile(p, re.IGNORECASE | re.UNICODE)
            for p in lang_data['hesitation_patterns']
        ]

        # Build filler set
        self.fillers = set(lang_data['filler_words'])
        if custom_fillers:
            self.fillers.update(custom_fillers)

    def is_hesitation(self, word: str) -> bool:
        """Check if word is a hesitation sound."""
        word_clean = word.strip().lower()
        return any(p.match(word_clean) for p in self.hesitation_patterns)

    def is_filler(self, word: str) -> bool:
        """Check if word is a filler word."""
        word_clean = word.strip().lower()
        # Remove punctuation for comparison
        word_base = re.sub(r'[.,!?…]+$', '', word_clean)
        return word_base in self.fillers

    def is_stutter_start(self, word: str, next_word: Optional[str]) -> bool:
        """
        Check if word is the start of a stutter pattern.

        Patterns:
        - "конне..." followed by "коннектор"
        - "пере-" followed by "переключение"
        """
        if next_word is None:
            return False

        word_clean = word.strip().lower()
        next_clean = next_word.strip().lower()

        # Check for false start markers
        if not (word_clean.endswith('...') or word_clean.endswith('-') or
                word_clean.endswith('…')):
            return False

        # Get the base of the partial word
        word_base = re.sub(r'[.\-…]+$', '', word_clean)

        if len(word_base) < 2:
            return False

        # Check if next word starts with the same prefix
        return (next_clean.startswith(word_base) and
                len(next_clean) > len(word_base))

    def clean(self, result: TranscriptionResult) -> CleanedTranscription:
        """
        Clean the entire transcription.

        Args:
            result: Original transcription result

        Returns:
            CleanedTranscription with cleaned result and stats
        """
        # Deep copy to preserve original
        raw_result = deepcopy(result)
        cleaned_result = deepcopy(result)

        stats = CleaningStats()

        # Process each segment
        for seg in cleaned_result.segments:
            seg_stats = self._clean_segment(seg)

            # Accumulate stats
            stats.original_word_count += seg_stats.original_word_count
            stats.cleaned_word_count += seg_stats.cleaned_word_count
            stats.removed_count += seg_stats.removed_count
            stats.stutters_fixed += seg_stats.stutters_fixed

            for word_type, count in seg_stats.removed_by_type.items():
                stats.removed_by_type[word_type] = (
                    stats.removed_by_type.get(word_type, 0) + count
                )

        return CleanedTranscription(
            result=cleaned_result,
            stats=stats,
            raw_result=raw_result
        )

    def _clean_segment(self, segment: SegmentResult) -> CleaningStats:
        """Clean a single segment."""
        stats = CleaningStats()

        cleaned_phrases = []

        for phrase in segment.phrases:
            cleaned_phrase, phrase_stats = self._clean_phrase(phrase)

            # Update stats
            stats.original_word_count += phrase_stats.original_word_count
            stats.cleaned_word_count += phrase_stats.cleaned_word_count
            stats.removed_count += phrase_stats.removed_count
            stats.stutters_fixed += phrase_stats.stutters_fixed

            for word_type, count in phrase_stats.removed_by_type.items():
                stats.removed_by_type[word_type] = (
                    stats.removed_by_type.get(word_type, 0) + count
                )

            # Only keep non-empty phrases (check both words and text for --timestamps none mode)
            if cleaned_phrase.words or cleaned_phrase.text:
                cleaned_phrases.append(cleaned_phrase)

        segment.phrases = cleaned_phrases
        segment.raw_text = ' '.join(p.text for p in cleaned_phrases)
        # Use text fallback for word count when no word-level data (--timestamps none mode)
        segment.word_count = sum(
            len(p.words) if p.words else len(p.text.split())
            for p in cleaned_phrases
        )

        return stats

    def _clean_phrase(self, phrase: TranscriptPhrase) -> tuple:
        """
        Clean a single phrase.

        Returns:
            (cleaned_phrase, stats)
        """
        stats = CleaningStats()

        # Handle phrases without word-level data (e.g., --timestamps none mode)
        # Skip cleaning and preserve original text
        if not phrase.words:
            stats.original_word_count = len(phrase.text.split()) if phrase.text else 0
            stats.cleaned_word_count = stats.original_word_count
            return phrase, stats

        stats.original_word_count = len(phrase.words)

        cleaned_words = []
        i = 0

        while i < len(phrase.words):
            word = phrase.words[i]
            word_text = word.word.strip()

            # Check for hesitation
            if self.remove_hesitations and self.is_hesitation(word_text):
                stats.removed_count += 1
                stats.removed_by_type['hesitation'] = (
                    stats.removed_by_type.get('hesitation', 0) + 1
                )
                i += 1
                continue

            # Check for filler
            if self.remove_fillers and self.is_filler(word_text):
                stats.removed_count += 1
                stats.removed_by_type['filler'] = (
                    stats.removed_by_type.get('filler', 0) + 1
                )
                i += 1
                continue

            # Check for stutter
            next_word = phrase.words[i + 1] if i + 1 < len(phrase.words) else None
            if (self.fix_stutters and next_word and
                self.is_stutter_start(word_text, next_word.word)):
                # Skip the partial word, keep the complete one
                # Use timing from partial word start to complete word end
                merged_word = TimestampedWord(
                    word=next_word.word,
                    start=word.start,
                    end=next_word.end,
                    confidence=next_word.confidence,
                    abs_start=word.abs_start,
                    abs_end=next_word.abs_end
                )
                cleaned_words.append(merged_word)
                stats.stutters_fixed += 1
                stats.removed_count += 1
                stats.removed_by_type['stutter'] = (
                    stats.removed_by_type.get('stutter', 0) + 1
                )
                i += 2  # Skip both words
                continue

            # Keep this word
            cleaned_words.append(word)
            i += 1

        stats.cleaned_word_count = len(cleaned_words)

        # Rebuild phrase
        cleaned_text = ' '.join(w.word for w in cleaned_words)
        cleaned_phrase = TranscriptPhrase(
            text=cleaned_text,
            start=cleaned_words[0].abs_start if cleaned_words else phrase.start,
            end=cleaned_words[-1].abs_end if cleaned_words else phrase.end,
            words=cleaned_words
        )

        return cleaned_phrase, stats


def clean_transcription(
    result: TranscriptionResult,
    remove_hesitations: bool = True,
    remove_fillers: bool = True,
    fix_stutters: bool = True,
    language: str = 'uk-UA'
) -> CleanedTranscription:
    """
    Convenience function to clean a transcription.

    Args:
        result: Original transcription
        remove_hesitations: Remove hesitation sounds
        remove_fillers: Remove filler words
        fix_stutters: Fix stutter patterns
        language: Language code (e.g. 'uk-UA', 'ru-RU', 'en-US')

    Returns:
        CleanedTranscription with stats
    """
    cleaner = TrashCleaner(
        remove_hesitations=remove_hesitations,
        remove_fillers=remove_fillers,
        fix_stutters=fix_stutters,
        language=language
    )
    return cleaner.clean(result)


def main():
    """Test the cleaner with sample data."""
    import sys

    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print("=" * 60)
    print("TRASH WORD CLEANER TEST")
    print("=" * 60)

    cleaner = TrashCleaner(language='uk-UA')

    # Test cases (Ukrainian)
    test_words = [
        # Hesitations
        "е", "ее", "е-е", "ем", "м", "мм", "м-м",
        # Fillers
        "ну", "от", "типу", "коротше", "значить",
        # Normal words
        "привіт", "це", "лекція", "архітектура"
    ]

    print("\nHesitation detection:")
    for word in test_words:
        is_hes = cleaner.is_hesitation(word)
        if is_hes:
            print(f"  '{word}' -> HESITATION")

    print("\nFiller detection:")
    for word in test_words:
        is_fil = cleaner.is_filler(word)
        if is_fil:
            print(f"  '{word}' -> FILLER")

    # Test stutter detection
    print("\nStutter detection:")
    stutter_tests = [
        ("конне...", "коннектор"),
        ("пере-", "переключение"),
        ("нор", "нормально"),
        ("привет", "мир"),  # Not a stutter
    ]

    for word1, word2 in stutter_tests:
        is_stutter = cleaner.is_stutter_start(word1, word2)
        status = "STUTTER" if is_stutter else "normal"
        print(f"  '{word1}' + '{word2}' -> {status}")

    # Test with mock transcription
    print("\n" + "=" * 60)
    print("Full cleaning test:")

    mock_words = [
        TimestampedWord("Е-е", 0.0, 0.3, 0.9, 0.0, 0.3),
        TimestampedWord("привіт,", 0.4, 0.7, 0.95, 0.4, 0.7),
        TimestampedWord("ну", 0.8, 1.0, 0.9, 0.8, 1.0),
        TimestampedWord("це", 1.1, 1.3, 0.92, 1.1, 1.3),
        TimestampedWord("конне...", 1.4, 1.7, 0.8, 1.4, 1.7),
        TimestampedWord("коннектор", 1.8, 2.3, 0.95, 1.8, 2.3),
        TimestampedWord("до", 2.4, 2.6, 0.9, 2.4, 2.6),
        TimestampedWord("бази", 2.7, 3.0, 0.95, 2.7, 3.0),
    ]

    mock_phrase = TranscriptPhrase(
        text="Е-е привіт, ну це конне... коннектор до бази",
        start=0.0,
        end=3.0,
        words=mock_words
    )

    mock_segment = SegmentResult(
        segment_index=0,
        segment_offset=0.0,
        phrases=[mock_phrase],
        raw_text=mock_phrase.text,
        word_count=len(mock_words)
    )

    from datetime import datetime
    mock_result = TranscriptionResult(
        source_path="test.wav",
        total_duration=3.0,
        language="uk-UA",
        model="gemini-2.5-flash",
        created_at=datetime.now().isoformat(),
        segments=[mock_segment]
    )

    print(f"\nLanguage: {cleaner.language}")
    print(f"Original: {mock_phrase.text}")
    print(f"Original words: {len(mock_words)}")

    cleaned = cleaner.clean(mock_result)

    print(f"\nCleaned: {cleaned.result.segments[0].phrases[0].text}")
    print(f"Cleaned words: {cleaned.stats.cleaned_word_count}")
    print(f"Removed: {cleaned.stats.removed_count}")
    print(f"  By type: {cleaned.stats.removed_by_type}")
    print(f"  Stutters fixed: {cleaned.stats.stutters_fixed}")

    # Show remaining words with timestamps
    print("\nRemaining words with timestamps:")
    for word in cleaned.result.segments[0].phrases[0].words:
        print(f"  [{word.abs_start:.2f}s - {word.abs_end:.2f}s] {word.word}")


if __name__ == '__main__':
    main()
