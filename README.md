# Gemini Video Transcription

Standalone video transcription tool using Google Gemini API. Extracts audio from video files, transcribes with configurable timestamp granularity, cleans filler words, and optionally improves punctuation.

## Prerequisites

- **Python 3.10+**
- **FFmpeg** installed and in PATH (`winget install FFmpeg` on Windows)
- **Google AI API key** from https://aistudio.google.com/app/apikey

## Installation

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key:

```
GOOGLE_API_KEY=your-api-key-here
```

## Usage

```bash
# Basic transcription (no timestamps, most reliable)
python video_transcribe.py lecture.mp4

# Transcribe a portion of the video
python video_transcribe.py lecture.mp4 --start 2:00 --end 10:00

# With sentence-level timestamps (good for subtitles)
python video_transcribe.py lecture.mp4 --timestamps sentence

# With word-level timestamps (detailed but less reliable)
python video_transcribe.py lecture.mp4 --timestamps word

# Generate SRT subtitles
python video_transcribe.py lecture.mp4 --format json txt srt --timestamps sentence

# Skip filler word cleaning
python video_transcribe.py lecture.mp4 --no-clean

# Improve punctuation with LLM post-processing
python video_transcribe.py lecture.mp4 --format-punctuation

# Transcribe Ukrainian audio (default)
python video_transcribe.py lecture.mp4

# Transcribe Russian audio
python video_transcribe.py lecture.mp4 --language ru-RU

# Transcribe English audio
python video_transcribe.py lecture.mp4 --language en-US

# Specify output directory
python video_transcribe.py lecture.mp4 --output-dir ./transcripts

# Test mode (first segment only)
python video_transcribe.py lecture.mp4 --test
```

### Time formats

`--start` and `--end` accept: seconds (`120`), MM:SS (`2:00`), or HH:MM:SS (`1:00:00`).

### Timestamp granularity

| Mode | JSON Size | Reliability | Use Case |
|------|-----------|-------------|----------|
| `none` (default) | ~50 lines | ~99% | Just transcript text, most reliable |
| `sentence` | ~200 lines | ~95% | Sentence-level timing, good for subtitles |
| `word` | ~9000 lines | ~70% | Word-level precision, often fails due to large JSON |

**SRT subtitles**: In `none` mode, text is automatically split into ~1-minute subtitle entries with estimated timing based on word count. For accurate per-sentence timing from the API, use `--timestamps sentence`.

## Output formats

- **JSON** (`*_timestamps.json`) — Full transcription with timestamps and metadata
- **TXT** (`*_transcript.txt`) — Text with inline timestamps `[HH:MM:SS]`
- **SRT** (`*.srt`) — Standard subtitle format (best with `--timestamps sentence`)

## Cost

Gemini 2.5 Flash: ~$0.0015/minute

| Duration | Estimated Cost |
|----------|---------------|
| 1-hour video | ~$0.09 |
| 3-hour lecture | ~$0.27 |

## Architecture

```
video_transcribe.py    CLI orchestrator
  ├── video_processor.py    FFmpeg: extract audio, convert, segment
  ├── gemini_transcribe.py  Gemini API transcription
  ├── trash_cleaner.py      Filler word removal (Russian)
  ├── punctuation_formatter.py  LLM punctuation improvement
  └── models.py             Shared data structures
```

Audio is split into 5-minute segments to avoid Gemini API timeout errors.

## Standalone usage

Individual components can be used independently:

```bash
# Extract and segment audio only
python video_processor.py video.mp4 --output-dir ./audio

# Transcribe a single audio file
python gemini_transcribe.py audio.wav --timestamps sentence

# Format punctuation on existing transcript
python punctuation_formatter.py transcript_timestamps.json
```
