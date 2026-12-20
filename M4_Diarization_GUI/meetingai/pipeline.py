"""End-to-end MeetingAI pipeline orchestrator connecting Audio -> VAD -> ASR -> Diarization -> Alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from .alignment import (
    AlignedTranscriptEntry,
    SpeakerTurn,
    align_transcript_with_speakers,
    export_aligned_txt,
    speaker_conditioned_chunks,
)
from .asr import WhisperTranscriber
from .audio_utils import LoadedAudio, load_and_normalize_audio
from .config import DiarizationConfig, OVERLAPPING_SPEECH_LIMITATION, VADConfig
from .diarization import DiarizationResult, ECAPASpeakerDiarizer
from .vad import SpeechInterval, rms_vad_intervals, split_long_intervals


class EmptySpeechError(RuntimeError):
    """Raised or signaled when an audio file contains no detectable speech."""


@dataclass
class MeetingPipelineOutput:
    loaded_audio: LoadedAudio
    vad_intervals: List[SpeechInterval]
    asr_chunks: List[SpeechInterval]
    diarization: DiarizationResult
    aligned_entries: List[AlignedTranscriptEntry]
    asr_processing_time_sec: float
    model_label: str
    empty_speech: bool
    limitation_note: str = OVERLAPPING_SPEECH_LIMITATION

    def to_json_dict(self) -> dict:
        return {
            "source_audio": self.loaded_audio.source_path,
            "sample_rate": self.loaded_audio.sample_rate,
            "duration_sec": round(self.loaded_audio.duration_sec, 3),
            "model_used": self.model_label,
            "asr_processing_time_sec": round(self.asr_processing_time_sec, 3),
            "empty_speech": self.empty_speech,
            "num_vad_intervals": len(self.vad_intervals),
            "num_speaker_turns": len(self.diarization.turns),
            "num_speakers_clustered": self.diarization.effective_num_speakers,
            "overlapping_speech_limitation": self.limitation_note,
            "speaker_turns": [
                {
                    "speaker": t.speaker,
                    "start": round(t.start, 3),
                    "end": round(t.end, 3),
                }
                for t in self.diarization.turns
            ],
            "transcript": [e.to_dict() for e in self.aligned_entries],
        }

    def to_txt(self) -> str:
        return export_aligned_txt(self.aligned_entries)


class MeetingAIPipeline:
    """Reusable end-to-end orchestrator sharing loaded Whisper and ECAPA models."""

    def __init__(self, device: str | None = None) -> None:
        self.transcriber = WhisperTranscriber(device=device)
        self.diarizer = ECAPASpeakerDiarizer(device=device)

    def run(
        self,
        audio_path: str | Path,
        num_speakers: int = 2,
        whisper_mode: str = "baseline",
        finetuned_checkpoint: str | Path | None = None,
        vad_config: VADConfig | None = None,
        diarization_config: DiarizationConfig | None = None,
        merge_consecutive_same_speaker: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> MeetingPipelineOutput:
        def notify(msg: str) -> None:
            if status_cb is not None:
                status_cb(msg)

        notify("Loading and normalizing audio (mono, 16 kHz)...")
        loaded = load_and_normalize_audio(audio_path)

        v_cfg = vad_config or VADConfig()
        notify("Running energy-based VAD...")
        vad_intervals = rms_vad_intervals(loaded.samples, loaded.sample_rate, v_cfg)

        if not vad_intervals:
            notify("No speech detected above VAD threshold.")
            return MeetingPipelineOutput(
                loaded_audio=loaded,
                vad_intervals=[],
                asr_chunks=[],
                diarization=DiarizationResult(
                    turns=[],
                    window_assignments=[],
                    num_windows=0,
                    effective_num_speakers=0,
                    embeddings_normalized=np.zeros((0, 192), dtype=np.float32),
                ),
                aligned_entries=[],
                asr_processing_time_sec=0.0,
                model_label=(
                    f"Fine-tuned ({Path(finetuned_checkpoint).name})"
                    if whisper_mode == "finetuned" and finetuned_checkpoint
                    else "Baseline (openai/whisper-small.en)"
                ),
                empty_speech=True,
            )

        # Detect speaker boundaries BEFORE recognition, not after a long mixed-speaker chunk.
        d_cfg = diarization_config or DiarizationConfig(num_speakers=num_speakers)
        d_cfg.num_speakers = num_speakers
        notify("Extracting frozen ECAPA-TDNN embeddings & clustering speakers...")
        diar_res = self.diarizer.diarize(
            audio=loaded.samples,
            speech_intervals=vad_intervals,
            sr=loaded.sample_rate,
            config=d_cfg,
        )
        speaker_chunks = speaker_conditioned_chunks(vad_intervals, diar_res.turns, v_cfg.max_chunk_sec)
        chunks = [SpeechInterval(t.start, t.end) for t in speaker_chunks]

        notify(f"Loading Whisper ({whisper_mode}) and transcribing {len(chunks)} chunk(s)...")
        asr_res = self.transcriber.transcribe_intervals(
            audio=loaded.samples,
            chunks=chunks,
            sr=loaded.sample_rate,
            mode=whisper_mode,
            finetuned_path=finetuned_checkpoint,
            deduplicate_boundaries=False,  # Disjoint speaker chunks: preserve genuine repeated words.
            progress_cb=lambda idx, total: notify(
                f"Transcribing chunk {idx}/{total} with {whisper_mode} Whisper..."
            ),
        )

        notify("Aligning recognized text with speaker turns...")
        aligned = align_transcript_with_speakers(
            transcript_segments=asr_res.segments,
            speaker_turns=speaker_chunks,
            merge_consecutive_same_speaker=merge_consecutive_same_speaker,
        )

        if not aligned:
            notify("VAD detected energy, but Whisper produced empty speech text.")
            return MeetingPipelineOutput(
                loaded_audio=loaded,
                vad_intervals=vad_intervals,
                asr_chunks=chunks,
                diarization=diar_res,
                aligned_entries=[],
                asr_processing_time_sec=asr_res.processing_time_sec,
                model_label=asr_res.model_label,
                empty_speech=True,
            )

        notify("Processing complete.")
        return MeetingPipelineOutput(
            loaded_audio=loaded,
            vad_intervals=vad_intervals,
            asr_chunks=chunks,
            diarization=diar_res,
            aligned_entries=aligned,
            asr_processing_time_sec=asr_res.processing_time_sec,
            model_label=asr_res.model_label,
            empty_speech=False,
        )

