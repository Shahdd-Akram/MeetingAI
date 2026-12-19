"""Align ASR transcript segments with diarized speaker turns by timestamp overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class SpeakerTurn:
    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    language: str = "en"


@dataclass
class AlignedTranscriptEntry:
    speaker: str
    start: float
    end: float
    text: str
    overlap_sec: float
    language: str = "en"

    def to_dict(self) -> Dict[str, object]:
        return {
            "speaker": self.speaker,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "overlap_sec": round(float(self.overlap_sec), 3),
            "language": self.language,
        }


def compute_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def align_transcript_with_speakers(
    transcript_segments: Sequence[TranscriptSegment],
    speaker_turns: Sequence[SpeakerTurn],
    merge_consecutive_same_speaker: bool = False,
) -> List[AlignedTranscriptEntry]:
    """
    Assign each ASR segment to the speaker turn with maximum timestamp overlap.
    Preserves strict chronological order. If no turn overlaps (e.g., tiny rounding gap),
    falls back to the temporally nearest speaker turn, or 'Speaker 1' if turns are empty.
    """
    if not transcript_segments:
        return []

    sorted_segs = sorted(transcript_segments, key=lambda s: (s.start, s.end))
    sorted_turns = sorted(speaker_turns, key=lambda t: (t.start, t.end))

    aligned: List[AlignedTranscriptEntry] = []
    for seg in sorted_segs:
        text = str(seg.text).strip()
        if not text:
            continue

        if not sorted_turns:
            aligned.append(
                AlignedTranscriptEntry(
                    speaker="Speaker 1",
                    start=seg.start,
                    end=seg.end,
                    text=text,
                    overlap_sec=0.0,
                    language=seg.language,
                )
            )
            continue

        # Accumulate total overlap per speaker across all turns overlapping this segment
        speaker_overlaps: Dict[str, float] = {}
        for turn in sorted_turns:
            ov = compute_overlap(seg.start, seg.end, turn.start, turn.end)
            if ov > 0.0:
                speaker_overlaps[turn.speaker] = speaker_overlaps.get(turn.speaker, 0.0) + ov

        if speaker_overlaps:
            best_speaker, best_overlap = max(
                speaker_overlaps.items(), key=lambda kv: (kv[1], kv[0])
            )
        else:
            seg_mid = 0.5 * (seg.start + seg.end)
            nearest_turn = min(
                sorted_turns,
                key=lambda t: min(
                    abs(seg_mid - t.start),
                    abs(seg_mid - t.end),
                    abs(seg_mid - 0.5 * (t.start + t.end)),
                ),
            )
            best_speaker = nearest_turn.speaker
            best_overlap = 0.0

        aligned.append(
            AlignedTranscriptEntry(
                speaker=best_speaker,
                start=float(seg.start),
                end=float(seg.end),
                text=text,
                overlap_sec=float(best_overlap),
                language=seg.language,
            )
        )

    if not merge_consecutive_same_speaker or len(aligned) <= 1:
        return aligned

    merged: List[AlignedTranscriptEntry] = [aligned[0]]
    for entry in aligned[1:]:
        prev = merged[-1]
        if entry.speaker == prev.speaker and (entry.start - prev.end) <= 1.0:
            merged[-1] = AlignedTranscriptEntry(
                speaker=prev.speaker,
                start=prev.start,
                end=max(prev.end, entry.end),
                text=f"{prev.text} {entry.text}".strip(),
                overlap_sec=prev.overlap_sec + entry.overlap_sec,
                language=prev.language,
            )
        else:
            merged.append(entry)
    return merged


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


def export_aligned_txt(entries: Sequence[AlignedTranscriptEntry]) -> str:
    lines = []
    for e in entries:
        lines.append(
            f"[{format_timestamp(e.start)} - {format_timestamp(e.end)}] {e.speaker}: {e.text}"
        )
    return "\n".join(lines)
