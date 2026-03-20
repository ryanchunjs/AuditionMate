"""
main.py
AuditionMate — Phase 1 entry point.

Usage (local MP3 file):
    python main.py --audio data/recordings/grave_take1.mp3 \
                   --score data/scores/sonata2.mxl \
                   --piece "Bach Sonata No. 2, Grave" \
                   --measures 1-23

Usage (YouTube link):
    python main.py --youtube "https://www.youtube.com/watch?v=XXXXXXXXXXX" \
                   --score data/scores/sonata2.mxl \
                   --piece "Bach Sonata No. 2, Grave" \
                   --measures 1-23

Note: --audio and --youtube are mutually exclusive. Provide exactly one.
"""

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from src.audio_features import extract_features, recommended_hop_length
from src.score_parser import parse_score, notes_to_chroma_sequence
from src.alignment import align, build_score_to_audio_map, note_timestamps
from src.intonation import extract_f0, analyze_intonation, summarize_intonation
from src.passage_classifier import (classify_notes, min_note_duration,
                                    summarize_passages)
from src.onset_alignment import (detect_onsets, refine_fast_passages,
                                  onset_coverage_summary)
from src.youtube import download_youtube_audio
from feedback.prompt_builder import build_prompt
from feedback.llm_client import get_feedback


def parse_measures(measures_str: str) -> tuple[int, int]:
    parts = measures_str.split('-')
    if len(parts) != 2:
        raise ValueError(
            f"--measures must be 'START-END', e.g. '1-23'. Got: '{measures_str}'"
        )
    return int(parts[0]), int(parts[1])


def resolve_audio(args) -> str:
    if args.youtube:
        print("Step 0/5: Downloading audio from YouTube...")
        return download_youtube_audio(args.youtube)
    if not os.path.exists(args.audio):
        raise FileNotFoundError(f"Audio file not found: {args.audio}")
    return args.audio


def run_pipeline(audio_path: str, score_path: str, piece_name: str,
                 measure_start: int = 1, measure_end: int = None) -> str:
    """
    Full Phase 1 pipeline:
        MP3 + MusicXML -> intonation metrics -> Claude feedback

    Step ordering:
        1. Parse score  (needed to choose hop_length before audio extraction)
        2. Extract audio features
        3. DTW alignment  (phrase-level score->audio mapping)
        4. Onset detection + refinement  (note-level timing for fast passages)
        5. Intonation analysis
        6. LLM feedback
    """

    # ── Step 1: Parse score ───────────────────────────────────────────────────
    print("Step 1/6: Parsing score...")
    if measure_end:
        print(f"          Using measures {measure_start}-{measure_end}")

    notes = parse_score(score_path,
                        measure_start=measure_start,
                        measure_end=measure_end)
    print(f"          {len(notes)} notes parsed")

    # Classify passages and pick hop length
    passages     = classify_notes(notes)
    passage_info = summarize_passages(passages)
    min_dur      = min_note_duration(notes)
    hop_length   = recommended_hop_length(min_dur)

    print(f"          Shortest note: {min_dur*1000:.0f}ms  "
          f"-> hop_length={hop_length} "
          f"({'high-res' if hop_length == 256 else 'standard'})")
    print(f"          Slow passages: {passage_info['slow_passage_notes']} notes "
          f"({passage_info['slow_pct']}%)")
    print(f"          Fast passages: {passage_info['fast_passage_notes']} notes "
          f"({passage_info['fast_pct']}%)")
    for region in passage_info.get('fast_passage_regions', []):
        print(f"            {region}")

    # ── Step 2: Audio features ────────────────────────────────────────────────
    print("Step 2/6: Extracting audio features...")
    audio      = extract_features(audio_path,
                                  hop_length=hop_length,
                                  min_note_duration=min_dur)
    frame_rate = audio["sr"] / audio["hop_length"]

    # ── Step 3: DTW alignment ─────────────────────────────────────────────────
    score_chroma = notes_to_chroma_sequence(
        notes,
        total_duration=audio["duration_seconds"],
        frame_rate=frame_rate,
    )
    score_original_len = score_chroma.shape[1]
    audio_len          = audio["chroma"].shape[1]
    print(f"          Score frames: {score_original_len} | "
          f"Audio frames: {audio_len}")

    print("Step 3/6: Running DTW alignment (phrase-level)...")
    if hop_length == 256:
        print("          (High-resolution mode — may take up to 2 minutes)")

    path          = align(score_chroma, audio["chroma"])
    alignment_map = build_score_to_audio_map(
        path,
        sr=audio["sr"],
        hop_length=audio["hop_length"],
        frame_rate=frame_rate,
        score_original_len=score_original_len,
        audio_len=audio_len,
    )
    aligned = note_timestamps(notes, alignment_map)

    # ── Step 4: Onset detection + refinement ──────────────────────────────────
    print("Step 4/6: Onset detection (note-level timing for fast passages)...")
    has_fast_passages = passage_info['fast_passage_notes'] > 0

    if has_fast_passages:
        onset_times = detect_onsets(audio_path,
                                    sr=audio["sr"],
                                    hop_length=audio["hop_length"])
        print(f"          {len(onset_times)} onsets detected in recording")

        aligned = refine_fast_passages(
            aligned_notes=aligned,
            passages=passages,
            onset_times=onset_times,
            tolerance_seconds=0.08,
        )
        onset_info = onset_coverage_summary(aligned)
        print(f"          Onset-refined: {onset_info['onset_refined_notes']} notes | "
              f"DTW-only: {onset_info['dtw_only_notes']} notes")
        print(f"          Avg onset match error: "
              f"{onset_info['avg_onset_match_error_ms']}ms")
    else:
        # All slow — no onset refinement needed
        for n in aligned:
            n["onset_refined"]     = False
            n["onset_distance_ms"] = None
        onset_info = onset_coverage_summary(aligned)
        print("          No fast passages — skipping onset refinement")

    # ── Step 5: Intonation analysis ───────────────────────────────────────────
    print("Step 5/6: Analyzing intonation...")
    f0_data    = extract_f0(audio_path,
                            sr=audio["sr"],
                            hop_length=audio["hop_length"])
    intonation = analyze_intonation(aligned, f0_data,
                                    sr=audio["sr"],
                                    hop_length=audio["hop_length"])
    summary    = summarize_intonation(intonation)

    # Attach passage and onset info for the LLM
    summary["passage_info"] = passage_info
    summary["onset_info"]   = onset_info

    # ── Step 6: LLM feedback ──────────────────────────────────────────────────
    print("Step 6/6: Generating feedback with Claude...")
    prompt   = build_prompt(
        piece_name=piece_name,
        intonation_summary=summary,
        worst_notes=summary.get("worst_offenders", []),
    )
    feedback = get_feedback(prompt)

    return feedback


def save_feedback(feedback: str, piece_name: str) -> str:
    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = piece_name.replace(" ", "_").replace(",", "")[:40]
    filename  = f"outputs/{timestamp}_{safe_name}.txt"
    with open(filename, "w") as f:
        f.write(f"AuditionMate Feedback - {piece_name}\n")
        f.write(f"Generated: {datetime.now().strftime('%B %d, %Y %H:%M')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(feedback)
    return filename


def main():
    parser = argparse.ArgumentParser(
        description="AuditionMate - AI violin feedback"
    )

    audio_group = parser.add_mutually_exclusive_group(required=True)
    audio_group.add_argument("--audio",
        help="Path to a local MP3 recording")
    audio_group.add_argument("--youtube",
        help="YouTube URL e.g. 'https://www.youtube.com/watch?v=XXXXXXXXXXX'")

    parser.add_argument("--score",    required=True,
        help="Path to MusicXML or MXL score file")
    parser.add_argument("--piece",    default="Unknown piece",
        help="Name of the piece (used in feedback header)")
    parser.add_argument("--measures", default=None,
        help="Measure range e.g. '1-23'. Omit to analyse entire score.")
    args = parser.parse_args()

    audio_path = resolve_audio(args)

    measure_start, measure_end = 1, None
    if args.measures:
        measure_start, measure_end = parse_measures(args.measures)

    feedback = run_pipeline(
        audio_path=audio_path,
        score_path=args.score,
        piece_name=args.piece,
        measure_start=measure_start,
        measure_end=measure_end,
    )

    print("\n" + "=" * 60)
    print("FEEDBACK")
    print("=" * 60)
    print(feedback)

    saved = save_feedback(feedback, args.piece)
    print(f"\nFeedback saved to: {saved}")


if __name__ == "__main__":
    main()
