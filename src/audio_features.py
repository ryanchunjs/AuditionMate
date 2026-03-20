"""
audio_features.py
Converts an MP3 file into chroma feature vectors using STFT.
Based on Chapter 3 of Müller's Fundamentals of Music Processing.

v2 changes:
- hop_length is now configurable (default 256 instead of 512).
  Smaller hop = better time resolution for fast passages.
  Tradeoff: DTW takes ~4x longer at hop=256 vs hop=512.
- Added a recommended_hop_length() helper that inspects the score
  and picks an appropriate hop size automatically.
"""

import librosa
import numpy as np


# Default hop lengths for different passage types
HOP_LENGTH_SLOW = 512   # ~23ms frames — fine for Bach Grave, slow movements
HOP_LENGTH_FAST = 256   # ~12ms frames — needed for Paganini, fast passages


def recommended_hop_length(min_note_duration_seconds: float) -> int:
    """
    Choose an appropriate hop length based on the shortest note in the score.

    Rule of thumb: we want at least 4 frames per note for a reliable
    F0 estimate. With sr=22050:
        hop=512 → ~23ms/frame → need notes >= 92ms
        hop=256 → ~12ms/frame → need notes >= 48ms

    Args:
        min_note_duration_seconds: duration of the shortest note
                                   in the passage to be analyzed

    Returns:
        Recommended hop_length (256 or 512)
    """
    if min_note_duration_seconds < 0.10:
        # Very fast passages (sextuplets at Paganini tempo etc.)
        # Even hop=256 will struggle — flag this for phrase-level analysis
        return 256
    elif min_note_duration_seconds < 0.20:
        # Fast passages — 16th notes at allegro tempo
        return 256
    else:
        # Moderate to slow — standard hop is fine
        return 512


def load_audio(mp3_path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Load an MP3 and return (waveform, sample_rate)."""
    waveform, sample_rate = librosa.load(mp3_path, sr=sr, mono=True)
    return waveform, sample_rate


def compute_chroma(waveform: np.ndarray, sr: int,
                   hop_length: int = 256) -> np.ndarray:
    """
    Compute a time-chroma representation from a waveform.

    Uses chroma_cqt (Constant-Q Transform based), which has better
    frequency resolution than chroma_stft for musical pitch tracking.

    Returns:
        chroma: (12, T) — L2-normalised chroma vectors
    """
    chroma = librosa.feature.chroma_cqt(
        y=waveform,
        sr=sr,
        hop_length=hop_length,
        norm=2,
    )
    return chroma


def extract_features(mp3_path: str,
                     hop_length: int = None,
                     min_note_duration: float = None) -> dict:
    """
    Full feature extraction pipeline for a single recording.

    Args:
        mp3_path:          Path to the MP3 file
        hop_length:        Override hop length. If None, auto-selected
                           based on min_note_duration.
        min_note_duration: Shortest note duration (seconds) in the score.
                           Used to auto-select hop_length if not overridden.

    Returns dict with:
        'chroma', 'sr', 'hop_length', 'duration_seconds'
    """
    waveform, sr = load_audio(mp3_path)

    # Auto-select hop length if not explicitly provided
    if hop_length is None:
        if min_note_duration is not None:
            hop_length = recommended_hop_length(min_note_duration)
        else:
            hop_length = HOP_LENGTH_SLOW  # safe default

    chroma   = compute_chroma(waveform, sr, hop_length)
    duration = librosa.get_duration(y=waveform, sr=sr)

    return {
        "chroma":            chroma,
        "sr":                sr,
        "hop_length":        hop_length,
        "duration_seconds":  duration,
    }