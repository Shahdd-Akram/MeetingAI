"""Evaluate Member 4 ECAPA-TDNN + K-means Diarization & Alignment on all 8 AMI Test Meetings."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from meetingai.alignment import export_aligned_txt
from meetingai.config import (
    BASELINE_TRANSCRIPT_CSV,
    DiarizationConfig,
    OUTPUTS_DIR,
    M3_RESULTS_DIR,
    OVERLAPPING_SPEECH_LIMITATION,
    TEST_CLIPS_CSV,
)
from meetingai.diarization import ECAPASpeakerDiarizer
from meetingai.vad import rms_vad_intervals
from meetingai.evaluation import (
    align_baseline_transcript_for_meeting,
    evaluate_speaker_diarization,
    reconstruct_ami_meeting,
)


def main() -> None:
    if not TEST_CLIPS_CSV.is_file():
        raise FileNotFoundError(f"Missing {TEST_CLIPS_CSV}")

    df_test = pd.read_csv(TEST_CLIPS_CSV)
    test_meetings = sorted(df_test["meeting_id"].unique().tolist())
    print(f"Evaluating Member 4 diarization on {len(test_meetings)} held-out test meetings: {test_meetings}")

    diarizer = ECAPASpeakerDiarizer()
    diarizer.load_model()

    per_meeting_rows = []
    # Do not overwrite the previous oracle-boundary evaluation; keep results distinguishable.
    out_dir = OUTPUTS_DIR / "integrated_v2"
    example_dir = out_dir / "example_aligned_transcripts"
    example_dir.mkdir(parents=True, exist_ok=True)

    t_start_all = time.perf_counter()

    for idx, meeting_id in enumerate(test_meetings, start=1):
        t0 = time.perf_counter()
        audio, ref_turns, _, mdf = reconstruct_ami_meeting(meeting_id)
        # Reference timestamps are used to reconstruct/evaluate, NOT to provide VAD intervals.
        speech_intervals = rms_vad_intervals(audio)
        num_ref_speakers = int(mdf["speaker"].nunique())
        # AMI test meetings have 4 speakers (A, B, C, D) -> clamped to [2, 4]
        k = 4  # The GUI requires the user to specify 2-4 speakers; AMI protocol uses four.

        diar_cfg = DiarizationConfig(
            num_speakers=k,
            window_sec=1.5,
            hop_sec=0.75,
            min_window_sec=0.4,
            merge_gap_sec=0.4,
            random_state=42,
        )
        diar_res = diarizer.diarize(audio=audio, speech_intervals=speech_intervals, config=diar_cfg)
        metrics = evaluate_speaker_diarization(
            meeting_id=meeting_id,
            ref_turns=ref_turns,
            pred_turns=diar_res.turns,
        )

        # Align Member 2's Whisper baseline transcript to our diarized turns
        aligned_entries = []
        # Use the same-hardware baseline retest when M3's result folder is present.
        retest_csv = M3_RESULTS_DIR / "whisper_baseline_retest_timestamped_transcript.csv"
        baseline_csv = retest_csv if retest_csv.is_file() else BASELINE_TRANSCRIPT_CSV
        if baseline_csv.is_file():
            aligned_entries = align_baseline_transcript_for_meeting(
                meeting_id=meeting_id,
                pred_turns=diar_res.turns,
                baseline_transcript_csv=baseline_csv,
            )
            (example_dir / f"{meeting_id}_baseline_aligned_transcript.txt").write_text(
                export_aligned_txt(aligned_entries),
                encoding="utf-8",
            )
            (example_dir / f"{meeting_id}_baseline_aligned_transcript.json").write_text(
                json.dumps([e.to_dict() for e in aligned_entries], indent=2),
                encoding="utf-8",
            )

        fine_csv = M3_RESULTS_DIR / "whisper_finetuned_timestamped_transcript.csv"
        if fine_csv.is_file():
            fine_entries = align_baseline_transcript_for_meeting(meeting_id, diar_res.turns, fine_csv)
            (example_dir / f"{meeting_id}_finetuned_aligned_transcript.txt").write_text(export_aligned_txt(fine_entries), encoding="utf-8")
            (example_dir / f"{meeting_id}_finetuned_aligned_transcript.json").write_text(json.dumps([e.to_dict() for e in fine_entries], indent=2), encoding="utf-8")

        elapsed = time.perf_counter() - t0
        row = {
            "meeting_id": metrics.meeting_id,
            "num_ref_clips": metrics.num_ref_clips,
            "num_ref_speakers": metrics.num_ref_speakers,
            "num_pred_speakers": metrics.num_pred_speakers,
            "num_windows": diar_res.num_windows,
            "num_merged_turns": len(diar_res.turns),
            "num_aligned_transcript_segments": len(aligned_entries),
            "total_ref_speech_sec": round(metrics.total_ref_speech_sec, 2),
            "matched_overlap_sec": round(metrics.matched_overlap_sec, 2),
            "time_weighted_agreement": round(metrics.time_weighted_agreement, 4),
            "ref_coverage_agreement": round(metrics.ref_coverage_agreement, 4),
            "clip_level_accuracy": round(metrics.clip_level_accuracy, 4),
            "diarization_error_rate": metrics.diarization_error_rate,
            "speaker_mapping": json.dumps(metrics.speaker_mapping),
            "processing_time_sec": round(elapsed, 2),
        }
        per_meeting_rows.append(row)
        print(
            f"[{idx}/{len(test_meetings)}] {meeting_id} | clips={metrics.num_ref_clips} | "
            f"time_agreement={metrics.time_weighted_agreement*100:.2f}% | "
            f"clip_acc={metrics.clip_level_accuracy*100:.2f}% | time={elapsed:.1f}s"
        )

    eval_df = pd.DataFrame(per_meeting_rows)
    eval_df.to_csv(out_dir / "diarization_evaluation_per_meeting.csv", index=False)

    summary = {
        "speaker_embedding_model": "speechbrain/spkrec-ecapa-voxceleb (frozen)",
        "clustering_method": "L2-normalized embeddings + scikit-learn KMeans",
        "num_meetings": len(per_meeting_rows),
        "total_clips": int(eval_df["num_ref_clips"].sum()),
        "mean_time_weighted_agreement": float(eval_df["time_weighted_agreement"].mean()),
        "mean_ref_coverage_agreement": float(eval_df["ref_coverage_agreement"].mean()),
        "mean_clip_level_accuracy": float(eval_df["clip_level_accuracy"].mean()),
        "mean_diarization_error_rate": float(eval_df["diarization_error_rate"].mean()),
        "evaluation_protocol": "Reconstructed non-overlapping AMI test clips; RMS VAD from audio; four user-specified speakers; no overlap separation. Transcript exports align precomputed M2/M3 clip transcripts, not live GUI inference.",
        "total_evaluation_time_sec": round(time.perf_counter() - t_start_all, 2),
        "overlapping_speech_limitation": OVERLAPPING_SPEECH_LIMITATION,
        "per_meeting": per_meeting_rows,
    }
    (out_dir / "diarization_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== Diarization Evaluation Complete ===")
    print(f"Mean Time-Weighted Label-Matched Agreement: {summary['mean_time_weighted_agreement']*100:.2f}%")
    print(f"Mean Clip-Level Label-Matched Accuracy:    {summary['mean_clip_level_accuracy']*100:.2f}%")
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()

