"""
onset_alignment.py
Onset-based note segmentation for fast passages.
Based on Müller §6.1 (onset detection via spectral novelty).

How it fits into the pipeline
──────────────────────────────
Normal flow (slow passages):
    score_parser → DTW alignment → intonation.analyze_intonation()
    DTW gives note-level timestamps directly.

Fast passage flow (this module):
    score_parser → DTW alignment → onset_alignment.refine_fast_passages()
                                 → intonation.analyze_intonation()
    DTW gives phrase-level timestamps.
    Onset detection subdivides each fast phrase into individual note boundaries.
    Those boundaries replace the DTW-derived timestamps for fast notes.

The key insight: DTW is reliable at the phrase level even when individual
notes blur in chroma. Onset detection is reliable at the note level because
it works on spectral flux (energy change), not pitch content.
"""

import numpy as np
import librosa
from src.passage_classifier import Passage, FAST_NOTE_THRESHOLD_SECONDS


def detect_onsets(audio_path: str, sr: int = 22050,
                  hop_length: int = 256) -> np.ndarray:
    """
    Detect note onset times (seconds) from a recording using
    spectral flux novelty (Müller §6.1.2).

    Spectral flux measures frame-to-frame changes in the magnitude
    spectrum. Sharp increases indicate note attacks — a bow change,
    a new finger placement, or a string crossing all produce a
    characteristic burst of broadband energy.

    Returns:
        onset_times: (N,) array of onset times in seconds
    """
    waveform, _ = librosa.load(audio_path, sr=sr, mono=True)

    # Compute onset strength envelope from spectral flux
    # aggregate='median' is more robust to harmonic noise than 'mean'
    onset_env = librosa.onset.onset_strength(
        y=waveform,
        sr=sr,
        hop_length=hop_length,
        aggregate=np.median,
        fmax=8000,   # focus on attack transient frequencies, not low drone
    )

    # Pick onset peaks with backtracking for precise timing
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,     # snap to nearest local minimum before the peak
        units='frames',
        delta=0.07,         # sensitivity: higher = fewer onsets detected
                            # 0.07 is a reasonable middle ground for violin
        wait=2,             # minimum gap between onsets (in frames)
                            # at hop=256: 2 frames = ~6ms, prevents double-triggers
    )

    onset_times = librosa.frames_to_time(
        onset_frames, sr=sr, hop_length=hop_length
    )

    return onset_times


def match_onsets_to_notes(onset_times: np.ndarray,
                          aligned_notes: list[dict],
                          tolerance_seconds: float = 0.08) -> list[dict]:
    """
    Match detected audio onset times to aligned score notes using
    nearest-neighbour matching on the DTW-warped timeline.

    For each score note in aligned_notes, find the closest detected
    onset within tolerance_seconds. If found, replace the DTW-derived
    audio_start_seconds with the onset time (more precise).

    Also recomputes note duration as the gap to the next onset,
    which is more accurate than the score duration for fast passages
    where notes overlap or are played shorter than written.

    Args:
        onset_times:     detected onset times from detect_onsets()
        aligned_notes:   note dicts from alignment.note_timestamps()
        tolerance_seconds: maximum distance to accept an onset match.
                           0.08s = 80ms, about one 16th note at 120 BPM.

    Returns:
        Updated list of note dicts with refined audio_start_seconds
        and duration_seconds where onsets were matched.
        Unmatched notes retain their DTW-derived timestamps.
    """
    if len(onset_times) == 0:
        return aligned_notes

    refined = []
    onset_arr = np.array(onset_times)

    for i, note in enumerate(aligned_notes):
        dtw_start = note["audio_start_seconds"]

        # Find closest onset to this note's DTW-predicted start
        diffs     = np.abs(onset_arr - dtw_start)
        best_idx  = int(np.argmin(diffs))
        best_dist = float(diffs[best_idx])

        if best_dist <= tolerance_seconds:
            # Found a close onset — use it as the precise start time
            precise_start = float(onset_arr[best_idx])

            # Duration = gap to next onset (or keep score duration if last note)
            if best_idx + 1 < len(onset_arr):
                next_onset = float(onset_arr[best_idx + 1])
                # Cap duration at score duration * 1.5 to avoid absorbing rests
                max_dur = note["duration_seconds"] * 1.5
                precise_dur = min(next_onset - precise_start, max_dur)
                # Floor at a minimum so very fast notes don't collapse to zero
                precise_dur = max(precise_dur, 0.03)
            else:
                precise_dur = note["duration_seconds"]

            refined.append({
                **note,
                "audio_start_seconds": precise_start,
                "duration_seconds":    precise_dur,
                "onset_refined":       True,
                "onset_distance_ms":   round(best_dist * 1000, 1),
            })
        else:
            # No close onset — keep DTW timestamp, flag as unrefined
            refined.append({**note, "onset_refined": False,
                            "onset_distance_ms": None})

    return refined


def refine_fast_passages(aligned_notes: list[dict],
                         passages: list[Passage],
                         onset_times: np.ndarray,
                         tolerance_seconds: float = 0.08) -> list[dict]:
    """
    Apply onset refinement only to notes in fast passages.
    Slow passage notes retain their DTW-derived timestamps unchanged.

    This is the main entry point called from main.py.

    Args:
        aligned_notes:  full list of aligned note dicts (all passages)
        passages:       passage classification from passage_classifier
        onset_times:    all detected onsets in the recording
        tolerance_seconds: matching tolerance (see match_onsets_to_notes)

    Returns:
        Full note list with fast-passage notes having onset-refined timestamps.
    """
    # Build a set of (measure, beat) tuples that belong to fast passages
    fast_note_keys = set()
    for p in passages:
        if p.kind == 'fast':
            for n in p.notes:
                fast_note_keys.add((n.measure, round(n.beat, 2)))

    # Split aligned notes into fast and slow
    fast_notes = [n for n in aligned_notes
                  if (n["measure"], round(n["beat"], 2)) in fast_note_keys]
    slow_notes = [n for n in aligned_notes
                  if (n["measure"], round(n["beat"], 2)) not in fast_note_keys]

    # Mark slow notes as not onset-refined
    for n in slow_notes:
        n["onset_refined"]       = False
        n["onset_distance_ms"]   = None

    if not fast_notes:
        return aligned_notes

    # Refine fast notes using onset matching
    refined_fast = match_onsets_to_notes(
        onset_times, fast_notes, tolerance_seconds
    )

    # Reconstruct full note list in original time order
    all_notes = slow_notes + refined_fast
    all_notes.sort(key=lambda n: n["audio_start_seconds"])

    # Report refinement stats
    n_refined  = sum(1 for n in refined_fast if n.get("onset_refined"))
    n_total    = len(fast_notes)
    print(f"          Onset refinement: {n_refined}/{n_total} fast notes "
          f"matched ({round(n_refined/n_total*100) if n_total else 0}%)")

    return all_notes


def onset_coverage_summary(aligned_notes: list[dict]) -> dict:
    """
    Produce a summary of onset refinement for the LLM prompt.
    """
    refined   = [n for n in aligned_notes if n.get("onset_refined")]
    unrefined = [n for n in aligned_notes if not n.get("onset_refined")]
    total     = len(aligned_notes)

    avg_dist = None
    if refined:
        avg_dist = round(float(np.mean(
            [n["onset_distance_ms"] for n in refined
             if n["onset_distance_ms"] is not None]
        )), 1)

    return {
        "total_notes":              total,
        "onset_refined_notes":      len(refined),
        "dtw_only_notes":           len(unrefined),
        "avg_onset_match_error_ms": avg_dist,
    }
