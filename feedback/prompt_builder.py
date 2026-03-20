"""
prompt_builder.py
Converts structured MIR analysis metrics into a prompt for Claude.
"""

SYSTEM_PROMPT = """You are an experienced violin teacher providing feedback on a student's performance.
You have been given structured data from an audio analysis system that measured the student's
intonation accuracy note-by-note, using a combination of DTW score alignment and onset
detection for fast passages.

Guidelines:
- Be specific: name the measures and beats where problems occur.
- Be musical: connect errors to their likely physical causes
  (bow arm, finger placement, shifting, thumb tension, string crossings).
- Vibrato context: for notes flagged with vibrato, treat deviations under
  20 cents as likely measurement variation rather than true pitch error.
  Only flag vibrato notes as out of tune if the error clearly exceeds
  normal vibrato range (>40 cents).
- Fast passage context: if onset_info shows a high proportion of
  onset-refined notes, the fast passage intonation data is more reliable
  than usual — comment on it accordingly.
- Coverage context: if fewer than 70% of notes were analyzed, acknowledge
  that short ornamental notes are difficult to measure and focus feedback
  on where the data is solid.
- Be encouraging: frame corrections as next steps, not failures.
- Prioritize: focus on the 2-3 most important issues.
- Be concise: 3-5 paragraphs.
- Assume intermediate level unless told otherwise.
"""


def build_prompt(piece_name: str, intonation_summary: dict,
                 worst_notes: list, tempo_note: str = "") -> str:

    total_score    = intonation_summary.get("total_notes_in_score", "?")
    total_analyzed = intonation_summary.get("total_notes_analyzed", "?")
    insufficient   = intonation_summary.get("notes_insufficient_data", 0)
    passage_info   = intonation_summary.get("passage_info", {})
    onset_info     = intonation_summary.get("onset_info", {})

    if isinstance(total_score, int) and total_score > 0:
        coverage_pct = round(total_analyzed / total_score * 100)
        coverage_str = f"{total_analyzed}/{total_score} ({coverage_pct}%)"
    else:
        coverage_str = str(total_analyzed)

    prompt_parts = [
        f"The student just performed: **{piece_name}**\n",
        "## Score analysis",
        f"- Slow (note-by-note) notes: "
        f"{passage_info.get('slow_passage_notes', 'N/A')} "
        f"({passage_info.get('slow_pct', '?')}%)",
        f"- Fast passage notes: "
        f"{passage_info.get('fast_passage_notes', 'N/A')} "
        f"({passage_info.get('fast_pct', '?')}%)",
    ]

    if passage_info.get('fast_passage_regions'):
        prompt_parts.append("- Fast passage locations: "
                            + ", ".join(passage_info['fast_passage_regions']))

    prompt_parts += [
        "",
        "## Alignment method",
        f"- DTW (phrase-level): all notes",
        f"- Onset-refined (note-level): "
        f"{onset_info.get('onset_refined_notes', 0)} fast-passage notes",
    ]
    if onset_info.get('avg_onset_match_error_ms') is not None:
        prompt_parts.append(
            f"- Average onset match precision: "
            f"{onset_info['avg_onset_match_error_ms']}ms"
        )

    prompt_parts += [
        "",
        "## Intonation analysis",
        f"- Notes successfully analyzed: {coverage_str}",
        f"  ({insufficient} notes had insufficient data)",
        f"- Median pitch error: "
        f"{intonation_summary.get('mean_error_cents', 'N/A')} cents "
        f"(positive = sharp, negative = flat)",
        f"- Standard deviation: "
        f"{intonation_summary.get('std_error_cents', 'N/A')} cents",
        f"- In tune (within 15 cents): "
        f"{intonation_summary.get('in_tune_notes', 'N/A')}",
        f"- Sharp (>+15 cents): "
        f"{intonation_summary.get('sharp_notes', 'N/A')}",
        f"- Flat (<-15 cents): "
        f"{intonation_summary.get('flat_notes', 'N/A')}",
    ]

    vibrato_count = intonation_summary.get("vibrato_notes_detected", 0)
    if vibrato_count and vibrato_count > 0:
        prompt_parts += ["", "## Vibrato",
                         f"- Notes with vibrato: {vibrato_count}"]
        rate  = intonation_summary.get("avg_vibrato_rate_hz")
        width = intonation_summary.get("avg_vibrato_width_cents")
        if rate:
            prompt_parts.append(
                f"- Avg rate: {rate} Hz (healthy: 5-7 Hz)"
            )
        if width:
            prompt_parts.append(
                f"- Avg width: {width} cents (typical: 30-60 cents)"
            )
        prompt_parts.append(
            "Note: small deviations on vibrato notes may be oscillation "
            "measurement, not true pitch error."
        )

    prompt_parts += ["", "## Most out-of-tune moments"]
    for note in worst_notes:
        direction = "sharp" if note["error_cents"] > 0 else "flat"
        tags = []
        if note.get("has_vibrato"):
            tags.append("vibrato")
        if note.get("onset_refined"):
            tags.append("onset-refined")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        prompt_parts.append(
            f"- Measure {note['measure']}, beat {note['beat']}: "
            f"{note['pitch']} — {abs(note['error_cents'])} cents "
            f"{direction}{tag_str}"
        )

    if tempo_note:
        prompt_parts += ["", "## Tempo / rhythm", tempo_note]

    prompt_parts += [
        "",
        "Please write detailed, constructive feedback for this student. "
        "Focus on 2-3 most important areas with specific, actionable "
        "advice for their next practice session."
    ]

    return "\n".join(prompt_parts)
