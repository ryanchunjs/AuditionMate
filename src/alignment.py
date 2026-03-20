"""
alignment.py
Aligns a score chroma sequence to an audio chroma sequence using DTW.
Based on Müller §3.2 — Dynamic Time Warping.

The key output is a warping path: a list of (score_frame, audio_frame) pairs
that tells you which moment in the audio corresponds to which beat in the score.
"""

import numpy as np
from fastdtw import fastdtw


def _safe_cosine(u: np.ndarray, v: np.ndarray) -> float:
    """
    Cosine distance that safely handles zero vectors.
    Returns 1.0 (maximum distance) if either vector is all zeros,
    avoiding the division-by-zero that crashes fastdtw.
    """
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0.0 or norm_v == 0.0:
        return 1.0
    return 1.0 - np.dot(u, v) / (norm_u * norm_v)


def _resample_chroma(chroma: np.ndarray, target_len: int) -> np.ndarray:
    """
    Resample a chroma sequence (12, T) to a new length along the time axis
    using linear interpolation. Used to bring score and audio to a comparable
    length before DTW, which dramatically improves reliability when the two
    sequences have very different lengths (e.g. score at written tempo vs
    actual performance tempo).
    """
    current_len = chroma.shape[1]
    if current_len == target_len:
        return chroma
    old_indices = np.linspace(0, current_len - 1, current_len)
    new_indices = np.linspace(0, current_len - 1, target_len)
    resampled = np.zeros((12, target_len))
    for i in range(12):
        resampled[i] = np.interp(new_indices, old_indices, chroma[i])
    return resampled


def align(score_chroma: np.ndarray, audio_chroma: np.ndarray) -> list[tuple[int, int]]:
    """
    Compute DTW alignment between score and audio chroma sequences.

    Handles the common case where the score reference (built from written
    tempo) is much longer or shorter than the actual recording by resampling
    the score sequence to match the audio length before alignment.
    DTW then fine-tunes the alignment within that rescaled space.

    Args:
        score_chroma: (12, T_score) — synthetic chroma from score_parser
        audio_chroma: (12, T_audio) — real chroma from audio_features

    Returns:
        path: list of (score_frame_idx, audio_frame_idx) pairs
    """
    audio_len = audio_chroma.shape[1]
    score_len = score_chroma.shape[1]

    # Resample score chroma to roughly match audio length.
    # This handles tempo differences between the written score BPM
    # and the actual performance tempo without breaking fastdtw.
    score_resampled = _resample_chroma(score_chroma, audio_len)

    # Transpose to (T, 12) — fastdtw expects sequences as rows
    score_seq = score_resampled.T.astype(np.float64)
    audio_seq = audio_chroma.T.astype(np.float64)

    # Replace any NaN or Inf that may have crept in
    score_seq = np.nan_to_num(score_seq, nan=0.0, posinf=0.0, neginf=0.0)
    audio_seq = np.nan_to_num(audio_seq, nan=0.0, posinf=0.0, neginf=0.0)

    _, path = fastdtw(score_seq, audio_seq, dist=_safe_cosine)
    return path


def build_score_to_audio_map(path: list[tuple[int, int]],
                              sr: int, hop_length: int,
                              frame_rate: float = 43.07,
                              score_original_len: int = None,
                              audio_len: int = None) -> dict:
    """
    Convert a warping path into a lookup: score_frame → audio_timestamp_seconds.

    Because we resampled the score before DTW, path indices are in the
    resampled space (both sequences have the same length). We map them
    back to original score frame indices here.

    Args:
        path: DTW warping path from align()
        sr: audio sample rate
        hop_length: STFT hop length
        frame_rate: score chroma frames per second
        score_original_len: original score chroma length before resampling
        audio_len: audio chroma length (same as resampled score length)
    """
    import librosa

    score_to_audio = {}
    for resampled_score_frame, audio_frame in path:
        # Map resampled frame index back to original score frame index
        if score_original_len and audio_len and audio_len > 0:
            original_score_frame = int(
                resampled_score_frame * score_original_len / audio_len
            )
        else:
            original_score_frame = resampled_score_frame

        audio_seconds = librosa.frames_to_time(
            audio_frame, sr=sr, hop_length=hop_length
        )
        # Keep the first (earliest) mapping for each score frame
        if original_score_frame not in score_to_audio:
            score_to_audio[original_score_frame] = audio_seconds

    return {
        "score_to_audio": score_to_audio,
        "frame_rate": frame_rate,
        "score_original_len": score_original_len,
        "audio_len": audio_len,
    }


def note_timestamps(notes: list, alignment_map: dict) -> list[dict]:
    """
    Use the alignment map to find the actual audio timestamp for each score note.

    Returns a list of dicts, one per note, with fields:
        - all original Note fields
        - 'audio_start_seconds': when this note actually occurs in the recording
    """
    frame_rate = alignment_map["frame_rate"]
    score_to_audio = alignment_map["score_to_audio"]
    available = sorted(score_to_audio.keys())

    result = []
    for note in notes:
        score_frame = int(note.start_seconds * frame_rate)
        nearest = min(available, key=lambda f: abs(f - score_frame))
        audio_start = score_to_audio[nearest]

        result.append({
            "pitch_midi": note.pitch_midi,
            "pitch_name": note.pitch_name,
            "score_start_seconds": note.start_seconds,
            "audio_start_seconds": audio_start,
            "duration_seconds": note.duration_seconds,
            "measure": note.measure,
            "beat": note.beat,
        })

    return result
