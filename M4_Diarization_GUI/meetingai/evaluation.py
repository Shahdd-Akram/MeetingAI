"""Evaluation utilities: Hungarian label-matched speaker agreement, WER loading, and AMI test meeting reconstruction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from .alignment import (
    AlignedTranscriptEntry,
    SpeakerTurn,
    TranscriptSegment,
    align_transcript_with_speakers,
    compute_overlap,
)
from .config import (
    AUDIO_PACKAGE_DIR,
    BASELINE_SUMMARY_JSON,
    BASELINE_TRANSCRIPT_CSV,
    TARGET_SAMPLE_RATE,
    TEST_CLIPS_CSV,
)
from .vad import SpeechInterval


@dataclass
class SpeakerEvalMetrics:
    meeting_id: str
    num_ref_clips: int
    num_ref_speakers: int
    num_pred_speakers: int
    total_ref_speech_sec: float
    total_overlap_covered_sec: float
    matched_overlap_sec: float
    time_weighted_agreement: float
    ref_coverage_agreement: float
    clip_level_accuracy: float
    speaker_mapping: Dict[str, str]
    diarization_error_rate: float | None = None


def resolve_ami_clip_path(audio_path: str) -> Path:
    """Resolve relative audio_path from test_clips.csv against MeetingAI_Team_Package."""
    p = Path(str(audio_path))
    candidates = [
        AUDIO_PACKAGE_DIR / p,
        AUDIO_PACKAGE_DIR / "audio_clips" / p.name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not find AMI clip '{audio_path}' under {AUDIO_PACKAGE_DIR}")


def reconstruct_ami_meeting(
    meeting_id: str,
    test_csv: Path = TEST_CLIPS_CSV,
    sr: int = TARGET_SAMPLE_RATE,
) -> Tuple[np.ndarray, List[SpeakerTurn], List[SpeechInterval], pd.DataFrame]:
    """
    Reconstruct an AMI test meeting timeline from Member 1's non-overlapping test clips.
    Returns (mono_16k_audio, ground_truth_turns, speech_intervals, meeting_df).
    """
    df = pd.read_csv(test_csv)
    mdf = df[df["meeting_id"] == meeting_id].sort_values(["start", "end"]).reset_index(drop=True)
    if mdf.empty:
        raise ValueError(f"No clips found for meeting_id={meeting_id} in {test_csv}")

    max_end = float(mdf["end"].max())
    total_samples = int(np.ceil((max_end + 0.5) * sr))
    meeting_audio = np.zeros((total_samples,), dtype=np.float32)

    ref_turns: List[SpeakerTurn] = []
    speech_intervals: List[SpeechInterval] = []

    for _, row in mdf.iterrows():
        clip_path = resolve_ami_clip_path(str(row["audio_path"]))
        clip_audio, clip_sr = sf.read(str(clip_path), dtype="float32", always_2d=False)
        if clip_audio.ndim > 1:
            clip_audio = np.mean(clip_audio, axis=1)
        if clip_sr != sr:
            clip_audio = librosa.resample(clip_audio, orig_sr=clip_sr, target_sr=sr)
        clip_audio = np.asarray(clip_audio, dtype=np.float32)

        s = float(row["start"])
        e = float(row["end"])
        start_sample = max(0, int(round(s * sr)))
        end_sample = min(total_samples, start_sample + len(clip_audio))
        copy_len = end_sample - start_sample
        if copy_len > 0:
            meeting_audio[start_sample:end_sample] = clip_audio[:copy_len]

        ref_turns.append(SpeakerTurn(speaker=str(row["speaker"]), start=s, end=e))
        speech_intervals.append(SpeechInterval(start=s, end=e))

    peak = float(np.max(np.abs(meeting_audio))) if len(meeting_audio) else 0.0
    if peak > 0.0:
        meeting_audio = meeting_audio / peak

    return meeting_audio, ref_turns, speech_intervals, mdf


def evaluate_speaker_diarization(
    meeting_id: str,
    ref_turns: Sequence[SpeakerTurn],
    pred_turns: Sequence[SpeakerTurn],
) -> SpeakerEvalMetrics:
    """
    Evaluate predicted speaker turns against reference turns using optimal
    one-to-one Hungarian label matching (speaker IDs are arbitrary).
    """
    ref_speakers = sorted({t.speaker for t in ref_turns})
    pred_speakers = sorted({t.speaker for t in pred_turns})

    if not ref_turns or not pred_turns:
        total_ref_sec = sum(t.duration for t in ref_turns)
        return SpeakerEvalMetrics(
            meeting_id=meeting_id,
            num_ref_clips=len(ref_turns),
            num_ref_speakers=len(ref_speakers),
            num_pred_speakers=len(pred_speakers),
            total_ref_speech_sec=float(total_ref_sec),
            total_overlap_covered_sec=0.0,
            matched_overlap_sec=0.0,
            time_weighted_agreement=0.0,
            ref_coverage_agreement=0.0,
            clip_level_accuracy=0.0,
            speaker_mapping={},
            diarization_error_rate=1.0 if total_ref_sec > 0 else None,
        )

    ref_idx = {s: i for i, s in enumerate(ref_speakers)}
    pred_idx = {s: j for j, s in enumerate(pred_speakers)}
    overlap_matrix = np.zeros((len(ref_speakers), len(pred_speakers)), dtype=np.float64)

    for r in ref_turns:
        ri = ref_idx[r.speaker]
        for p in pred_turns:
            if p.end <= r.start or p.start >= r.end:
                continue
            ov = compute_overlap(r.start, r.end, p.start, p.end)
            if ov > 0.0:
                overlap_matrix[ri, pred_idx[p.speaker]] += ov

    row_ind, col_ind = linear_sum_assignment(-overlap_matrix)
    mapping: Dict[str, str] = {}
    matched_sec = 0.0
    for r_i, p_j in zip(row_ind, col_ind):
        pred_label = pred_speakers[p_j]
        ref_label = ref_speakers[r_i]
        mapping[pred_label] = ref_label
        matched_sec += float(overlap_matrix[r_i, p_j])

    total_ref_sec = float(sum(t.duration for t in ref_turns))
    total_overlap_covered = float(overlap_matrix.sum())
    # Non-overlapping reference/prediction timeline: missed speech + false alarms + confusion.
    total_pred_sec = sum(t.duration for t in pred_turns)
    missed = max(0.0, total_ref_sec - total_overlap_covered)
    false_alarm = max(0.0, total_pred_sec - total_overlap_covered)
    confusion = max(0.0, total_overlap_covered - matched_sec)
    der = (missed + false_alarm + confusion) / total_ref_sec if total_ref_sec > 0 else None
    time_weighted_agreement = (
        matched_sec / total_overlap_covered if total_overlap_covered > 0.0 else 0.0
    )
    ref_coverage_agreement = matched_sec / total_ref_sec if total_ref_sec > 0.0 else 0.0

    # Clip-level accuracy: assign each ref clip to predicted speaker with largest overlap
    correct_clips = 0
    for r in ref_turns:
        best_pred = None
        best_ov = 0.0
        scores: Dict[str, float] = {}
        for p in pred_turns:
            if p.end <= r.start or p.start >= r.end:
                continue
            ov = compute_overlap(r.start, r.end, p.start, p.end)
            if ov > 0.0:
                scores[p.speaker] = scores.get(p.speaker, 0.0) + ov
        if scores:
            best_pred = max(scores.items(), key=lambda kv: kv[1])[0]
            best_ov = scores[best_pred]
        if best_pred and best_ov > 0.0 and mapping.get(best_pred) == r.speaker:
            correct_clips += 1

    clip_acc = correct_clips / len(ref_turns) if ref_turns else 0.0

    return SpeakerEvalMetrics(
        meeting_id=meeting_id,
        num_ref_clips=len(ref_turns),
        num_ref_speakers=len(ref_speakers),
        num_pred_speakers=len(pred_speakers),
        total_ref_speech_sec=total_ref_sec,
        total_overlap_covered_sec=total_overlap_covered,
        matched_overlap_sec=matched_sec,
        time_weighted_agreement=float(time_weighted_agreement),
        ref_coverage_agreement=float(ref_coverage_agreement),
        clip_level_accuracy=float(clip_acc),
        speaker_mapping=mapping,
        diarization_error_rate=der,
    )


def align_baseline_transcript_for_meeting(
    meeting_id: str,
    pred_turns: Sequence[SpeakerTurn],
    baseline_transcript_csv: Path = BASELINE_TRANSCRIPT_CSV,
) -> List[AlignedTranscriptEntry]:
    """Load Member 2's baseline timestamped transcript for a meeting and align to speaker turns."""
    df = pd.read_csv(baseline_transcript_csv)
    mdf = df[df["meeting_id"] == meeting_id].sort_values(["start", "end"])
    segs = [
        TranscriptSegment(start=float(r["start"]), end=float(r["end"]), text=str(r["text"]))
        for _, r in mdf.iterrows()
    ]
    return align_transcript_with_speakers(segs, pred_turns)


def load_baseline_wer_summary(path: Path = BASELINE_SUMMARY_JSON) -> Dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

