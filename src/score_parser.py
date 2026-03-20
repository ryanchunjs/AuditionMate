"""
score_parser.py
Parses a MusicXML score into a structured note list and a
synthetic chroma feature sequence for DTW alignment.
Based on Müller Chapter 3 — score as a reference sequence.

How to get MusicXML files:
  - Export from MuseScore (free): File → Export → MusicXML
  - Export from Finale or Sibelius
  - Download from IMSLP (some scores include MusicXML)
"""

from dataclasses import dataclass
import xml.etree.ElementTree as ET
import zipfile
import numpy as np


@dataclass
class Note:
    pitch_midi: int        # MIDI note number (e.g., 69 = A4)
    pitch_name: str        # e.g., "E4"
    start_seconds: float
    duration_seconds: float
    measure: int
    beat: float


def _midi_from_pitch(step: str, alter: float, octave: int) -> int:
    """Convert a MusicXML pitch (step, alter, octave) to a MIDI number."""
    step_map = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    return (octave + 1) * 12 + step_map[step] + int(alter)


def parse_score(musicxml_path: str,
                measure_start: int = 1,
                measure_end: int = None) -> list[Note]:
    """
    Parse a MusicXML or MXL file into a flat list of Note objects with
    absolute time positions in seconds.

    Args:
        musicxml_path: path to a .xml or .mxl file
        measure_start: first measure to include (1-indexed, inclusive)
        measure_end:   last measure to include (1-indexed, inclusive).
                       None means parse to the end of the score.

    Returns:
        List of Note objects sorted by start time, filtered to the
        requested measure range.

    Example:
        # Parse only the Grave from BWV 1003
        notes = parse_score('sonata2.mxl', measure_start=1, measure_end=23)
    """
    # --- Load XML content (handles both .mxl zip and plain .xml) ---
    if musicxml_path.endswith('.mxl'):
        with zipfile.ZipFile(musicxml_path) as z:
            xml_name = next(
                n for n in z.namelist()
                if n.endswith('.xml') and 'container' not in n
            )
            content = z.read(xml_name).decode('utf-8')
    else:
        with open(musicxml_path, 'r', encoding='utf-8') as f:
            content = f.read()

    root = ET.fromstring(content)
    all_measures = [e for e in root.iter() if e.tag == 'measure']

    # --- Clamp measure range to what actually exists ---
    total_measures = len(all_measures)
    start_idx = max(0, measure_start - 1)           # convert to 0-indexed
    end_idx   = (measure_end if measure_end is not None
                 else total_measures)                # inclusive → exclusive
    end_idx   = min(end_idx, total_measures)
    selected_measures = all_measures[start_idx:end_idx]

    if not selected_measures:
        raise ValueError(
            f"No measures found in range {measure_start}–{measure_end}. "
            f"Score has {total_measures} measures total."
        )

    # --- Read global divisions (ticks per quarter note) from first measure ---
    divisions = 1
    for e in root.iter():
        if e.tag == 'divisions':
            divisions = int(e.text)
            break

    # --- Read tempo from first <sound tempo="..."> element ---
    bpm = 60.0  # fallback
    for e in root.iter():
        if e.tag == 'sound' and e.get('tempo'):
            bpm = float(e.get('tempo'))
            break

    seconds_per_tick = 60.0 / (bpm * divisions)

    # --- Walk selected measures, accumulating absolute tick position ---
    # First compute the tick offset at the START of measure_start
    # by summing durations of all measures before it
    tick_offset = 0
    for m in all_measures[:start_idx]:
        for note in m.iter():
            if note.tag == 'note':
                # Only count notes in the first voice to avoid double-counting chords
                voice = note.find('voice')
                chord = note.find('chord')
                dur_el = note.find('duration')
                if chord is None and dur_el is not None:
                    tick_offset += int(dur_el.text)

    # --- Parse notes from selected measures ---
    notes = []
    current_tick = tick_offset

    for m in selected_measures:
        measure_num = int(m.get('number', 0))
        beat_tick = 0          # ticks within this measure
        beats_per_quarter = 1  # updated by time signature if present

        # Check for time signature change in this measure
        ts = m.find('.//time')
        if ts is not None:
            beats_el = ts.find('beats')
            beat_type_el = ts.find('beat-type')
            if beats_el is not None and beat_type_el is not None:
                beat_type = int(beat_type_el.text)
                # beat-type tells us what note gets one beat
                # quarter = 4, eighth = 8, half = 2
                beats_per_quarter = beat_type / 4.0

        for note_el in m.iter():
            if note_el.tag != 'note':
                continue

            dur_el  = note_el.find('duration')
            rest_el = note_el.find('rest')
            pitch_el = note_el.find('pitch')
            chord_el = note_el.find('chord')

            if dur_el is None:
                continue

            duration_ticks = int(dur_el.text)

            # Chord notes share the same start tick as the previous note
            if chord_el is not None:
                note_start_tick = current_tick - prev_duration_ticks
            else:
                note_start_tick = current_tick
                prev_duration_ticks = duration_ticks
                current_tick += duration_ticks
                beat_tick += duration_ticks

            # Skip rests — they advance time but produce no Note
            if rest_el is not None or pitch_el is None:
                continue

            step    = pitch_el.find('step').text
            octave  = int(pitch_el.find('octave').text)
            alter_el = pitch_el.find('alter')
            alter   = float(alter_el.text) if alter_el is not None else 0.0

            midi    = _midi_from_pitch(step, alter, octave)
            alter_str = ('#' if alter > 0 else ('b' if alter < 0 else ''))
            pitch_name = f"{step}{alter_str}{octave}"

            start_sec    = note_start_tick * seconds_per_tick
            duration_sec = duration_ticks  * seconds_per_tick

            # Beat position within measure (1-indexed quarter notes)
            beat = (note_start_tick - tick_offset) / divisions + 1
            # Recompute relative to measure start
            beat = ((note_start_tick - (current_tick - beat_tick
                     if chord_el is None else current_tick - prev_duration_ticks
                     - beat_tick + beat_tick)) / divisions) + 1

            notes.append(Note(
                pitch_midi=midi,
                pitch_name=pitch_name,
                start_seconds=start_sec,
                duration_seconds=duration_sec,
                measure=measure_num,
                beat=round(float(beat), 2),
            ))

    return sorted(notes, key=lambda n: n.start_seconds)


def notes_to_chroma_sequence(notes: list[Note], total_duration: float,
                              frame_rate: float = 43.07) -> np.ndarray:
    """
    Convert a list of Note objects into a synthetic chroma sequence
    that can be compared against the audio chroma via DTW.

    frame_rate: frames per second (librosa default: 22050 / 512 ≈ 43.07 Hz)

    Returns:
        chroma: ndarray of shape (12, T_score)
    """
    n_frames = int(np.ceil(total_duration * frame_rate))
    chroma = np.zeros((12, n_frames))

    for note in notes:
        start_frame = int(note.start_seconds * frame_rate)
        end_frame   = int((note.start_seconds + note.duration_seconds) * frame_rate)
        end_frame   = min(end_frame, n_frames)
        pitch_class = note.pitch_midi % 12   # 0=C, 1=C#, ..., 11=B
        chroma[pitch_class, start_frame:end_frame] = 1.0

    # L2-normalise each frame (matches how audio chroma is normalised)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    chroma = chroma / norms

    return chroma