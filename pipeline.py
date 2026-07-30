"""
NLP303 – Assignment 3: Speech Recognition & Processing
=======================================================
End-to-end pipeline: audio input → Whisper transcription →
NLP preprocessing → analysis → voice output.

Usage:
    python pipeline.py --source mic
    python pipeline.py --source file --filepath sample.wav
    python pipeline.py --source text --text "Your text here"
"""

from __future__ import annotations

import argparse
import os
import string
import tempfile
from collections import Counter

import nltk
import pyttsx3
import speech_recognition as sr
from faster_whisper import WhisperModel
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

nltk.download("punkt",         quiet=True)
nltk.download("punkt_tab",     quiet=True)
nltk.download("stopwords",     quiet=True)
nltk.download("vader_lexicon", quiet=True)

whisper_model = WhisperModel("base", device="cpu", compute_type="int8")


# ---------------------------------------------------------------------------
# Text-to-speech
# ---------------------------------------------------------------------------

def speak(text: str) -> None:
    """Convert text to speech using pyttsx3."""
    engine = pyttsx3.init()
    engine.setProperty("rate", 155)
    engine.setProperty("volume", 0.9)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_audio_file(filepath: str) -> str | None:
    """
    Transcribe speech from a .wav audio file using Faster-Whisper.

    Parameters:
        filepath: Path to the .wav file.

    Returns:
        Transcript string, or None if transcription fails.
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found — '{filepath}'")
        return None

    print(f"Transcribing file: {filepath}")
    segments, info = whisper_model.transcribe(filepath, beam_size=5)
    transcript = " ".join(segment.text for segment in segments).strip()

    if not transcript:
        print("Error: No speech detected in the file.")
        return None

    print(f"Detected language : {info.language} ({info.language_probability:.0%} confidence)")
    print(f"[File Transcription]\n  → {transcript}")
    return transcript


def transcribe_microphone(duration: int = 10) -> str | None:
    """
    Capture and transcribe live microphone input using Faster-Whisper.

    Parameters:
        duration: Maximum recording duration in seconds (default 10).

    Returns:
        Transcript string, or None if transcription fails.
    """
    recogniser = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("Calibrating for ambient noise — please wait...")
            recogniser.adjust_for_ambient_noise(source, duration=1)
            print(f"Listening... Speak now. (up to {duration} seconds)")
            audio_data = recogniser.listen(source, timeout=10, phrase_time_limit=duration)
    except sr.WaitTimeoutError:
        print("Error: No speech detected within the timeout period.")
        return None

    print("Audio captured — transcribing with Whisper...")
    tmp_path = tempfile.mktemp(suffix=".wav")

    try:
        with open(tmp_path, "wb") as f:
            f.write(audio_data.get_wav_data())

        segments, info = whisper_model.transcribe(tmp_path, beam_size=5)
        transcript = " ".join(segment.text for segment in segments).strip()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not transcript:
        print("Error: No speech could be transcribed.")
        return None

    print(f"Detected language : {info.language} ({info.language_probability:.0%} confidence)")
    print(f"[Microphone Transcription]\n  → {transcript}")
    return transcript


# ---------------------------------------------------------------------------
# NLP preprocessing
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> dict:
    """
    Run the five-step NLP preprocessing pipeline on a transcript.

    Steps: lowercase → remove punctuation → tokenise →
           remove stopwords → Porter stemming.

    Parameters:
        text: Raw transcript string.

    Returns:
        Dictionary containing each intermediate representation.
    """
    stemmer    = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    lowercased      = text.lower()
    cleaned         = lowercased.translate(str.maketrans("", "", string.punctuation))
    tokens          = word_tokenize(cleaned)
    filtered_tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    stemmed_tokens  = [stemmer.stem(t) for t in filtered_tokens]

    return {
        "original":        text,
        "lowercased":      lowercased,
        "cleaned":         cleaned,
        "tokens":          tokens,
        "filtered_tokens": filtered_tokens,
        "stemmed_tokens":  stemmed_tokens,
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyse_text(processed: dict) -> dict:
    """
    Compute word frequency and VADER sentiment from preprocessed text.

    Parameters:
        processed: Output dictionary from preprocess_text().

    Returns:
        Dictionary of analysis results.
    """
    word_freq    = Counter(processed["filtered_tokens"])
    top_keywords = word_freq.most_common(5)
    total_words  = len(processed["tokens"])
    unique_words = len(set(processed["filtered_tokens"]))

    sia            = SentimentIntensityAnalyzer()
    scores         = sia.polarity_scores(processed["original"])
    compound_score = scores["compound"]

    if compound_score >= 0.05:
        sentiment_label = "Positive"
    elif compound_score <= -0.05:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    return {
        "total_words":      total_words,
        "unique_words":     unique_words,
        "top_keywords":     top_keywords,
        "sentiment_label":  sentiment_label,
        "sentiment_scores": scores,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def display_results(processed: dict, analysis: dict) -> None:
    """Print a structured report of preprocessing stages and analysis results."""
    div = "=" * 62

    print(f"\n{div}")
    print("  NLP ANALYSIS RESULTS")
    print(div)
    print(f"  Original Transcript  : {processed['original']}")
    print()
    print("  [ Preprocessing Pipeline ]")
    print(f"  1. Lowercased        : {processed['lowercased']}")
    print(f"  2. Punctuation Rmvd  : {processed['cleaned']}")
    print(f"  3. Tokens            : {processed['tokens']}")
    print(f"  4. Filtered Tokens   : {processed['filtered_tokens']}")
    print(f"  5. Stemmed Tokens    : {processed['stemmed_tokens']}")
    print()
    print("  [ Analysis Results ]")
    print(f"  Total Word Count     : {analysis['total_words']}")
    print(f"  Unique Keywords      : {analysis['unique_words']}")
    print(f"  Top 5 Keywords       : {analysis['top_keywords']}")
    print(f"  Sentiment            : {analysis['sentiment_label']}")
    print(f"  VADER Scores         : {analysis['sentiment_scores']}")
    print(div)


def voice_response(analysis: dict) -> None:
    """Build and speak an adaptive natural-language summary of the analysis."""
    top_words = [word for word, _ in analysis["top_keywords"][:3]]

    if len(top_words) == 0:
        keyword_phrase = "no notable keywords were identified"
    elif len(top_words) == 1:
        keyword_phrase = f"the top keyword was {top_words[0]}"
    else:
        joined = ", ".join(top_words[:-1]) + f" and {top_words[-1]}"
        keyword_phrase = f"the most frequent keywords were {joined}"

    sentiment_phrases = {
        "Positive": "The overall tone of your speech was positive.",
        "Negative": "The overall tone of your speech was negative.",
        "Neutral":  "The overall tone of your speech was neutral.",
    }
    sentiment_phrase = sentiment_phrases.get(
        analysis["sentiment_label"], "Sentiment could not be determined."
    )

    response = (
        f"Analysis complete. "
        f"Your speech contained {analysis['total_words']} words, "
        f"with {analysis['unique_words']} unique keywords after filtering. "
        f"In terms of content, {keyword_phrase}. "
        f"{sentiment_phrase}"
    )

    print(f"\n  [ Voice Response ]\n  {response}\n")
    speak(response)


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------

def run_pipeline(source: str = "mic", filepath: str = None) -> None:
    """
    Run the full five-stage pipeline from audio input to voice output.

    Parameters:
        source:   'mic' for microphone, 'file' for audio file.
        filepath: Path to .wav file (required when source='file').
    """
    print(f"\n{'='*62}")
    print(f"  Speech Analysis Pipeline  |  Source: {source.upper()}")
    print(f"{'='*62}")

    print("\n[Stage 1] Transcribing audio...")
    if source == "file":
        if not filepath:
            print("Error: filepath is required when source='file'.")
            return
        transcript = transcribe_audio_file(filepath)
    elif source == "mic":
        transcript = transcribe_microphone()
    else:
        print(f"Error: Unknown source '{source}'. Use 'mic' or 'file'.")
        return

    if not transcript:
        speak("I could not understand the audio. Please try again.")
        return

    print("\n[Stage 2] Preprocessing text...")
    processed = preprocess_text(transcript)

    print("\n[Stage 3] Analysing text...")
    analysis = analyse_text(processed)

    print("\n[Stage 4] Displaying results...")
    display_results(processed, analysis)

    print("\n[Stage 5] Generating voice response...")
    voice_response(analysis)


def run_pipeline_from_text(text: str) -> None:
    """
    Run the NLP stages directly from a text string, bypassing transcription.

    Parameters:
        text: Input text to process.
    """
    print(f"\n{'='*62}")
    print("  Speech Analysis Pipeline  |  Source: TEXT (bypass)")
    print(f"{'='*62}")
    print("\n[Bypass] Text input provided — skipping transcription step.")

    processed = preprocess_text(text)
    analysis  = analyse_text(processed)
    display_results(processed, analysis)
    voice_response(analysis)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NLP303 Speech Analysis Pipeline")
    parser.add_argument(
        "--source",
        choices=["mic", "file", "text"],
        default="mic",
        help="Input source: mic, file, or text (default: mic)",
    )
    parser.add_argument("--filepath", help="Path to .wav file (required if --source=file)")
    parser.add_argument("--text",     help="Text string to analyse (required if --source=text)")
    args = parser.parse_args()

    if args.source == "text":
        if not args.text:
            print("Error: --text is required when --source=text")
        else:
            run_pipeline_from_text(args.text)
    else:
        run_pipeline(source=args.source, filepath=args.filepath)
