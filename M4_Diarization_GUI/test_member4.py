"""Automated verification tests for Member 4 (Diarization, Alignment, Pipeline & GUI)."""

from __future__ import annotations

import json
import sys
import tempfile
import tkinter as tk
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

PACKAGE_PARENT = Path(__file__).resolve().parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from meetingai.alignment import (
    SpeakerTurn,
    TranscriptSegment,
    align_transcript_with_speakers,
    export_aligned_txt,
    speaker_conditioned_chunks,
)
from meetingai.audio_utils import InvalidAudioError, load_and_normalize_audio
from meetingai.config import AUDIO_PACKAGE_DIR, TEST_CLIPS_CSV, VADConfig
from meetingai.evaluation import evaluate_speaker_diarization
from meetingai.pipeline import MeetingAIPipeline
from meetingai.vad import SpeechInterval, rms_vad_intervals, split_long_intervals


def test_invalid_audio_handling() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Missing file
        try:
            load_and_normalize_audio(tmp_dir / "missing.wav")
            raise AssertionError("Expected InvalidAudioError for missing file")
        except InvalidAudioError:
            pass

        # 0-byte file
        empty_file = tmp_dir / "empty.wav"
        empty_file.write_bytes(b"")
        try:
            load_and_normalize_audio(empty_file)
            raise AssertionError("Expected InvalidAudioError for 0-byte file")
        except InvalidAudioError:
            pass

        # Corrupted non-audio file
        bad_file = tmp_dir / "corrupted.wav"
        bad_file.write_text("not actually audio bytes", encoding="utf-8")
        try:
            load_and_normalize_audio(bad_file)
            raise AssertionError("Expected InvalidAudioError for corrupted file")
        except InvalidAudioError:
            pass
    print("[PASS] Invalid audio handling")


def test_vad_and_chunk_splitting() -> None:
    sr = 16000
    silent = np.zeros((sr * 2,), dtype=np.float32)
    assert rms_vad_intervals(silent, sr) == [], "Silent audio should yield empty VAD"

    # Long 45s interval should split into 30s + 15s
    chunks = split_long_intervals([SpeechInterval(2.0, 47.0)], max_sec=30.0)
    assert len(chunks) == 2
    assert abs(chunks[0].start - 2.0) < 1e-6 and abs(chunks[0].end - 32.0) < 1e-6
    assert abs(chunks[1].start - 32.0) < 1e-6 and abs(chunks[1].end - 47.0) < 1e-6
    print("[PASS] VAD silence & max-30s chunk splitting")


def test_alignment_and_hungarian_eval() -> None:
    turns = [
        SpeakerTurn("Speaker 1", 0.0, 5.0),
        SpeakerTurn("Speaker 2", 5.0, 11.0),
    ]
    segs = [
        TranscriptSegment(5.2, 9.5, "second speaker text"),
        TranscriptSegment(0.5, 4.8, "first speaker text"),
    ]
    aligned = align_transcript_with_speakers(segs, turns)
    assert len(aligned) == 2
    # Must preserve chronological order
    assert aligned[0].start < aligned[1].start
    assert aligned[0].speaker == "Speaker 1"
    assert aligned[1].speaker == "Speaker 2"
    txt = export_aligned_txt(aligned)
    assert "Speaker 1: first speaker text" in txt

    # Hungarian label-matched agreement with arbitrary IDs (Speaker 1 == B, Speaker 2 == A)
    ref = [SpeakerTurn("B", 0.0, 5.0), SpeakerTurn("A", 5.0, 11.0)]
    metrics = evaluate_speaker_diarization("SYNTH", ref, turns)
    assert abs(metrics.time_weighted_agreement - 1.0) < 1e-6
    assert abs(metrics.clip_level_accuracy - 1.0) < 1e-6
    print("[PASS] Transcript alignment & Hungarian speaker evaluation")


def test_end_to_end_pipeline_and_empty_speech() -> None:
    pipeline = MeetingAIPipeline()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # 1. Empty / silent WAV
        silent_wav = tmp_dir / "silent.wav"
        sf.write(str(silent_wav), np.zeros((16000 * 2,), dtype=np.float32), 16000)
        res_empty = pipeline.run(silent_wav, num_speakers=2, whisper_mode="baseline")
        assert res_empty.empty_speech is True
        assert res_empty.aligned_entries == []

        # 2. Real two-speaker AMI composite WAV (1 clip from Speaker A + 1 clip from Speaker B)
        df = pd.read_csv(TEST_CLIPS_CSV)
        mdf = df[df["meeting_id"] == "ES2004a"]
        clip_a = mdf[(mdf["speaker"] == "A") & (mdf["duration"] >= 2.0)].iloc[0]
        clip_b = mdf[(mdf["speaker"] == "B") & (mdf["duration"] >= 2.0)].iloc[0]

        import librosa
        wav_a, _ = librosa.load(str(AUDIO_PACKAGE_DIR / clip_a["audio_path"]), sr=16000, mono=True)
        wav_b, _ = librosa.load(str(AUDIO_PACKAGE_DIR / clip_b["audio_path"]), sr=16000, mono=True)
        gap = np.zeros((8000,), dtype=np.float32)
        combined = np.concatenate([wav_a, gap, wav_b]).astype(np.float32)

        two_spk_wav = tmp_dir / "two_speakers_ami.wav"
        sf.write(str(two_spk_wav), combined, 16000, subtype="PCM_16")

        res = pipeline.run(
            two_spk_wav,
            num_speakers=2,
            whisper_mode="baseline",
            vad_config=VADConfig(threshold=0.005),
        )
        assert res.empty_speech is False, "Expected non-empty speech on AMI composite"
        assert len({t.speaker for t in res.diarization.turns}) == 2
        assert len({e.speaker for e in res.aligned_entries if e.speaker != 'Unknown'}) == 2
        payload = res.to_json_dict()
        assert "transcript" in payload and len(payload["transcript"]) >= 1
        assert json.loads(json.dumps(payload))["num_speakers_clustered"] == 2
        print(
            f"[PASS] End-to-end real Whisper + ECAPA pipeline: "
            f"{len(res.aligned_entries)} aligned entries, "
            f"{res.diarization.effective_num_speakers} speaker(s)"
        )
        for e in res.aligned_entries:
            print(f"       [{e.start:.2f}s - {e.end:.2f}s] {e.speaker}: {e.text}")


def test_gui_smoke() -> None:
    from gui_app import MeetingAIGUI

    root = tk.Tk()
    root.withdraw()
    app = MeetingAIGUI(root)
    app._load_evaluation_summary()
    root.update_idletasks()
    app._on_close()
    print("[PASS] MeetingAIGUI smoke test")


if __name__ == "__main__":
    test_invalid_audio_handling()
    test_vad_and_chunk_splitting()
    test_alignment_and_hungarian_eval()
    test_end_to_end_pipeline_and_empty_speech()
    test_gui_smoke()
    print("\nALL MEMBER 4 TESTS PASSED.")

