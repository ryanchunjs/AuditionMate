"""
intonation.py
Measures intonation accuracy by comparing the student's actual pitch
against the expected pitch from the score, in cents.
Based on Müller §8.2 — fundamental frequency estimation.

100 cents = 1 semitone. Human pitch perception threshold: ~5-10 cents.
A trained teacher notices errors beyond ~15 cents. >50 cents = clearly out of tune.

v5 changes vs v4:
- Fixed the note dropout problem: previously ~60% of notes (32nd notes and
  shorter) were silently discarded because MIN_FRAMES_REQUIRED=5 was a
  single global threshold. Short notes at performance tempo have only 2-4
  trusted frames by construction, not because of bad audio.
- Solution: adaptive minimum frames based on note duration. Long notes
  still require 5 frames; short notes require as few as 1. The plausibility
  gate (MAX_PLAUSIBLE_ERROR_CENTS) still filters bad frames either way.
- Confidence threshold lowered from 0.8 to 0.65. On short notes, 0.8 was
  discarding genuine signal — pyin simply has less signal to work with on
  a 0.15s note than a 1.2s note.
- Vibrato detection unchanged but now only runs on notes long enough to
  complete at least one vibrato cycle (>0.2s at min 4.5Hz rate).
"""

import numpy as np
import librosa
from scipy.signal import find_peaks


# ── tuneable constants ────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD      = 0.65  # lowered from 0.8 — short notes need more leniency
MAX_PLAUSIBLE_ERROR_CENTS = 80    # discard frames beyond this after octave correction

# Vibrato detection
VIBRATO_RATE_MIN_HZ       = 4.5
VIBRATO_RATE_MAX_HZ       = 8.5
VIBRATO_WIDTH_MIN_CENTS   = 15
# Minimum note duration (seconds) to attempt vibrato detection —
# need at least one full oscillation cycle at the slowest vibrato rate
VIBRATO_MIN_NOTE_DURATION = 1.0 / VIBRATO_RATE_MIN_HZ  # ~0.22s

# ─────────────────────────────────────────────────────────────────────────────


def _min_frames_for_duration(duration_seconds: float) -> int:
    """
    Return the minimum number of trusted frames required to report a note,
    scaled to the note's duration.

    Long notes: require 5 frames (robust median estimate).
    Short notes: require as few as 1 frame (best we can do — still gated
                 by MAX_PLAUSIBLE_ERROR_CENTS for reliability).

    Thresholds chosen so that at 50 BPM on YouTube-quality audio
    (~65% of frames pass at confidence 0.65), 32nd notes (~0.15s, ~4
    raw frames, ~2-3 trusted) still qualify.
    """
    if duration_seconds >= 0.5:    # 8th note or longer at ~60 BPM
        return 5
    elif duration_seconds >= 0.25: # 16th note range
        return 3
    elif duration_seconds >= 0.10: # 32nd note range
        return 2
    else:
        return 1                   # grace notes / very short ornaments


def extract_f0(mp3_path: str, sr: int = 22050,
               hop_length: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract F0 trajectory from a recording using pyin.

    Returns:
        f0:         (T,) Hz per frame, 0.0 for low-confidence frames
        confidence: (T,) voicing probability in [0, 1]
    """
    waveform, _ = librosa.load(mp3_path, sr=sr, mono=True)

    f0_raw, voiced_flag, voiced_probs = librosa.pyin(
        waveform,
        sr=sr,
        fmin=librosa.note_to_hz("G3"),
        fmax=librosa.note_to_hz("A6"),
        hop_length=hop_length,
        fill_na=0.0,
    )

    f0 = np.where(voiced_probs >= CONFIDENCE_THRESHOLD, f0_raw, 0.0)
    f0 = np.nan_to_num(f0, nan=0.0)

    return f0, voiced_probs


def midi_to_hz(midi_pitch: int) -> float:
    """MIDI pitch -> frequency in Hz (equal temperament)."""
    return 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))


def correct_and_gate(f0_hz: float, expected_hz: float):
    """
    Snap F0 to nearest octave of expected pitch, discard if still implausible.
    Returns corrected Hz or None.
    """
    if f0_hz <= 0 or expected_hz <= 0:
        return None

    raw_cents    = 1200.0 * np.log2(f0_hz / expected_hz)
    n_octaves    = round(-raw_cents / 1200.0)
    corrected_hz = f0_hz * (2.0 ** n_octaves)
    corrected_c  = 1200.0 * np.log2(corrected_hz / expected_hz)

    if abs(corrected_c) > MAX_PLAUSIBLE_ERROR_CENTS:
        return None

    return corrected_hz


def detect_vibrato(cents_trajectory: np.ndarray,
                   frame_rate: float) -> dict:
    """
    Detect periodic pitch oscillation consistent with violin vibrato.
    Only called on notes long enough for at least one vibrato cycle.
    """
    if len(cents_trajectory) < 10:
        return {"has_vibrato": False, "rate_hz": None, "width_cents": None}

    min_dist = int(frame_rate / VIBRATO_RATE_MAX_HZ)
    peaks,  _ = find_peaks( cents_trajectory, distance=min_dist)
    troughs,_ = find_peaks(-cents_trajectory, distance=min_dist)

    if len(peaks) < 2 or len(troughs) < 2:
        return {"has_vibrato": False, "rate_hz": None, "width_cents": None}

    all_intervals = np.concatenate([
        np.diff(peaks) / frame_rate,
        np.diff(troughs) / frame_rate,
    ])
    mean_period = float(np.mean(all_intervals))
    rate_hz     = 1.0 / mean_period if mean_period > 0 else 0.0
    width_cents = float(np.mean(cents_trajectory[peaks])
                        - np.mean(cents_trajectory[troughs]))

    has_vibrato = (VIBRATO_RATE_MIN_HZ <= rate_hz <= VIBRATO_RATE_MAX_HZ
                   and width_cents >= VIBRATO_WIDTH_MIN_CENTS)

    return {
        "has_vibrato": has_vibrato,
        "rate_hz":     round(rate_hz, 1)     if has_vibrato else None,
        "width_cents": round(width_cents, 1) if has_vibrato else None,
    }


def analyze_intonation(aligned_notes: list,
                       f0_data: tuple,
                       sr: int, hop_length: int) -> list:
    """
    For each aligned note, measure intonation using the median cents value.
    Uses adaptive frame requirements based on note duration.
    """
    f0_trajectory, confidence = f0_data
    frame_rate = sr / hop_length
    results = []

    for note in aligned_notes:
        expected_hz   = midi_to_hz(note["pitch_midi"])
        duration_sec  = note["duration_seconds"]
        min_frames    = _min_frames_for_duration(duration_sec)

        start_frame = max(0, librosa.time_to_frames(
            note["audio_start_seconds"], sr=sr, hop_length=hop_length
        ))
        end_frame = min(len(f0_trajectory), librosa.time_to_frames(
            note["audio_start_seconds"] + duration_sec,
            sr=sr, hop_length=hop_length,
        ))

        note_f0 = f0_trajectory[start_frame:end_frame]
        voiced  = note_f0[note_f0 > 0]

        if len(voiced) == 0:
            results.append({**note,
                "mean_cents_error": None, "max_cents_error": None,
                "intonation_label": "no pitch detected",
                "frames_analyzed": 0,
                "vibrato": {"has_vibrato": False,
                            "rate_hz": None, "width_cents": None}})
            continue

        trusted = [c for c in
                   (correct_and_gate(f, expected_hz) for f in voiced)
                   if c is not None]

        if len(trusted) < min_frames:
            results.append({**note,
                "mean_cents_error": None, "max_cents_error": None,
                "intonation_label": "insufficient data",
                "frames_analyzed": len(trusted),
                "vibrato": {"has_vibrato": False,
                            "rate_hz": None, "width_cents": None}})
            continue

        cents_traj   = np.array([1200.0 * np.log2(f / expected_hz)
                                 for f in trusted])

        # Only attempt vibrato detection on notes long enough for a full cycle
        if duration_sec >= VIBRATO_MIN_NOTE_DURATION:
            vibrato_info = detect_vibrato(cents_traj, frame_rate)
        else:
            vibrato_info = {"has_vibrato": False,
                            "rate_hz": None, "width_cents": None}

        center_cents = float(np.median(cents_traj))
        max_err      = float(np.max(np.abs(cents_traj)))

        abs_center = abs(center_cents)
        if abs_center < 15:
            label = "in tune"
        elif abs_center < 30:
            label = "slightly sharp" if center_cents > 0 else "slightly flat"
        else:
            label = "sharp" if center_cents > 0 else "flat"

        results.append({**note,
            "mean_cents_error": round(center_cents, 1),
            "max_cents_error":  round(max_err, 1),
            "intonation_label": label,
            "frames_analyzed":  len(trusted),
            "vibrato":          vibrato_info})

    return results


def summarize_intonation(intonation_results: list) -> dict:
    """
    Aggregate statistics for the LLM prompt.
    Includes vibrato summary and note coverage report.
    """
    total_attempted = len(intonation_results)
    valid = [
        r for r in intonation_results
        if r["mean_cents_error"] is not None
    ]
    insufficient = sum(1 for r in intonation_results
                       if r["intonation_label"] == "insufficient data")
    no_pitch     = sum(1 for r in intonation_results
                       if r["intonation_label"] == "no pitch detected")

    if not valid:
        return {"error": "No reliably pitched notes detected - check audio quality"}

    errors        = [r["mean_cents_error"] for r in valid]
    sharp_count   = sum(1 for e in errors if e > 15)
    flat_count    = sum(1 for e in errors if e < -15)
    in_tune_count = len(valid) - sharp_count - flat_count

    vibrato_notes     = [r for r in valid
                         if r.get("vibrato", {}).get("has_vibrato")]
    avg_vibrato_rate  = (float(np.mean([r["vibrato"]["rate_hz"]
                                        for r in vibrato_notes]))
                         if vibrato_notes else None)
    avg_vibrato_width = (float(np.mean([r["vibrato"]["width_cents"]
                                        for r in vibrato_notes]))
                         if vibrato_notes else None)

    worst_notes = sorted(
        valid, key=lambda r: abs(r["mean_cents_error"] or 0), reverse=True
    )[:5]

    return {
        "total_notes_in_score":   total_attempted,
        "total_notes_analyzed":   len(valid),
        "notes_insufficient_data": insufficient,
        "notes_no_pitch_detected": no_pitch,
        "mean_error_cents":       round(float(np.mean(errors)), 1),
        "std_error_cents":        round(float(np.std(errors)), 1),
        "sharp_notes":            sharp_count,
        "flat_notes":             flat_count,
        "in_tune_notes":          in_tune_count,
        "vibrato_notes_detected": len(vibrato_notes),
        "avg_vibrato_rate_hz":    round(avg_vibrato_rate, 1)
                                  if avg_vibrato_rate  else None,
        "avg_vibrato_width_cents":round(avg_vibrato_width, 1)
                                  if avg_vibrato_width else None,
        "worst_offenders": [
            {"measure":     n["measure"],
             "beat":        n["beat"],
             "pitch":       n["pitch_name"],
             "error_cents": n["mean_cents_error"],
             "has_vibrato": n.get("vibrato", {}).get("has_vibrato", False)}
            for n in worst_notes
        ],
    }
