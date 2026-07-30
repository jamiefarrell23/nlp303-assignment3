# NLP303 – Assignment 3: Speech Recognition & Processing

An end-to-end speech analysis pipeline built in Python. Takes audio from a microphone or `.wav` file, transcribes it using Whisper, runs NLP preprocessing and sentiment analysis, then speaks the results back to you.

---

## Features

- **Two input modes** — live microphone or pre-recorded `.wav` file
- **Offline transcription** — Faster-Whisper (base model, INT8) with no API key needed
- **Five-step NLP pipeline** — lowercase → strip punctuation → tokenise → remove stopwords → Porter stemming
- **Text analysis** — word frequency, top 5 keywords, VADER sentiment scoring
- **Voice output** — adaptive TTS summary via pyttsx3
- **Text bypass mode** — skip transcription and run NLP directly on a string

---

## Requirements

- Python 3.10+
- A working microphone (for mic input mode)

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `pyaudio` can be tricky to install on some systems.
> - **Windows:** `pip install pipwin && pipwin install pyaudio`
> - **macOS:** `brew install portaudio && pip install pyaudio`
> - **Linux:** `sudo apt install portaudio19-dev && pip install pyaudio`

---

## Usage

**Microphone input (default):**
```bash
python pipeline.py --source mic
```

**Audio file input:**
```bash
python pipeline.py --source file --filepath sample.wav
```

**Text input (bypasses transcription):**
```bash
python pipeline.py --source text --text "Your text goes here"
```

---

## Pipeline Stages

| Stage | Function | Description |
|-------|----------|-------------|
| 1 | `transcribe_audio_file` / `transcribe_microphone` | Whisper transcription |
| 2 | `preprocess_text` | 5-step NLP cleaning |
| 3 | `analyse_text` | Frequency + VADER sentiment |
| 4 | `display_results` | Structured console report |
| 5 | `voice_response` | Spoken TTS summary |

---

## Example Output

```
==============================================================
  NLP ANALYSIS RESULTS
==============================================================
  Original Transcript  : Artificial intelligence is transforming...

  [ Preprocessing Pipeline ]
  1. Lowercased        : artificial intelligence is transforming...
  2. Punctuation Rmvd  : artificial intelligence is transforming...
  3. Tokens            : ['artificial', 'intelligence', 'is', ...]
  4. Filtered Tokens   : ['artificial', 'intelligence', 'transforming', ...]
  5. Stemmed Tokens    : ['artifici', 'intellig', 'transform', ...]

  [ Analysis Results ]
  Total Word Count     : 42
  Unique Keywords      : 28
  Top 5 Keywords       : [('language', 3), ('model', 2), ...]
  Sentiment            : Positive
  VADER Scores         : {'neg': 0.0, 'neu': 0.764, 'pos': 0.236, 'compound': 0.8126}
==============================================================
```

---

## Known Limitations

- Only `.wav` input is supported (no `.mp3` or `.ogg`)
- Microphone input requires physical hardware access
- Whisper base model may struggle with strong accents
- VADER sentiment is English-only
- No persistent storage — results are not saved between runs

---

## Possible Extensions

- GUI via `tkinter` or `Gradio`
- Video input by extracting audio with `ffmpeg`
- Replace VADER with a fine-tuned transformer classifier

---

## Assignment Info

**Course:** NLP303 Natural Language Processing  
**Assignment:** 3 — Speech Recognition & Processing
