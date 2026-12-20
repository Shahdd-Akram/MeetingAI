"""MeetingAI Member 4 — Speaker Diarization, Alignment & Integrated GUI."""

from .config import (
    DEFAULT_ECAPA_MODEL,
    DEFAULT_WHISPER_MODEL,
    DiarizationConfig,
    OVERLAPPING_SPEECH_LIMITATION,
    TARGET_SAMPLE_RATE,
    VADConfig,
)

__all__ = [
    "DEFAULT_ECAPA_MODEL",
    "DEFAULT_WHISPER_MODEL",
    "DiarizationConfig",
    "OVERLAPPING_SPEECH_LIMITATION",
    "TARGET_SAMPLE_RATE",
    "VADConfig",
]

