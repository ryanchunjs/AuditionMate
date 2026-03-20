"""
passage_classifier.py
Classifies regions of a parsed score as 'slow' or 'fast' based on
local note density, and groups fast passages into phrase-level windows
for analysis.

Why this matters:
    Note-by-note intonation analysis is reliable for notes >= ~80ms
    (8th notes at moderate tempo and longer). For faster passages,
    individual note alignment breaks down. Instead, we analyze fast
    passages as groups — computing a phrase-level intonation profile
    rather than per-note errors.

Based on Müller Chapter 6 (onset/novelty analysis) for the concept
of local density estimation.
"""

from dataclasses import dataclass
import numpy as np


# A note is considered "fast" if its duration falls below this threshold.
# 0.15s ≈ a 16th note at ♩=100, or a 32nd note at ♩=50.
FAST_NOTE_THRESHOLD_SECONDS = 0.15

# Minimum number of consecutive fast notes to call it a "fast passage"
FAST_PASSAGE_MIN_NOTES = 4


@dataclass
class Passage:
    """A contiguous group of notes classified as slow or fast."""
    kind: str                # 'slow' or 'fast'
    notes: list              # list of Note objects
    start_seconds: float
    end_seconds: float
    measure_start: int
    measure_end: int


def classify_notes(notes: list) -> list[Passage]:
    """
    Group a flat note list into Passage objects, alternating between
    'slow' (analyzable note-by-note) and 'fast' (analyze as phrases).

    Args:
        notes: sorted list of Note objects from score_parser

    Returns:
        List of Passage objects in time order
    """
    if not notes:
        return []

    passages = []
    current_kind  = None
    current_notes = []

    for note in notes:
        is_fast = note.duration_seconds < FAST_NOTE_THRESHOLD_SECONDS

        # Tentative kind for this note
        tentative = 'fast' if is_fast else 'slow'

        if current_kind is None:
            current_kind  = tentative
            current_notes = [note]
        elif tentative == current_kind:
            current_notes.append(note)
        else:
            # Switching kind — but only commit a fast passage if it's
            # long enough. A single fast note inside a slow passage
            # (e.g. a grace note) doesn't warrant a separate passage.
            if (current_kind == 'fast'
                    and len(current_notes) < FAST_PASSAGE_MIN_NOTES):
                # Absorb short fast runs back into surrounding slow passage
                current_kind  = tentative
                current_notes.extend([note])
            else:
                passages.append(_make_passage(current_kind, current_notes))
                current_kind  = tentative
                current_notes = [note]

    if current_notes:
        passages.append(_make_passage(current_kind, current_notes))

    return passages


def _make_passage(kind: str, notes: list) -> Passage:
    return Passage(
        kind          = kind,
        notes         = notes,
        start_seconds = notes[0].start_seconds,
        end_seconds   = notes[-1].start_seconds + notes[-1].duration_seconds,
        measure_start = notes[0].measure,
        measure_end   = notes[-1].measure,
    )


def min_note_duration(notes: list) -> float:
    """Return the shortest note duration in a note list (seconds)."""
    if not notes:
        return 1.0
    return min(n.duration_seconds for n in notes)


def summarize_passages(passages: list[Passage]) -> dict:
    """
    Produce a human-readable summary of passage classification.
    Useful for debugging and for telling the LLM what was measurable.
    """
    slow = [p for p in passages if p.kind == 'slow']
    fast = [p for p in passages if p.kind == 'fast']

    slow_notes = sum(len(p.notes) for p in slow)
    fast_notes = sum(len(p.notes) for p in fast)
    total      = slow_notes + fast_notes

    return {
        "total_notes":          total,
        "slow_passage_notes":   slow_notes,
        "fast_passage_notes":   fast_notes,
        "slow_pct":             round(slow_notes / total * 100) if total else 0,
        "fast_pct":             round(fast_notes / total * 100) if total else 0,
        "slow_passages":        len(slow),
        "fast_passages":        len(fast),
        "fast_passage_regions": [
            f"mm. {p.measure_start}–{p.measure_end} "
            f"({len(p.notes)} notes, "
            f"{p.end_seconds - p.start_seconds:.1f}s)"
            for p in fast
        ],
    }
