"""Energy-based Voice Activity Detection (VAD) compatible with Member 2's pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import librosa
import numpy as np

from .config import TARGET_SAMPLE_RATE, VADConfig


@dataclass
class SpeechInterval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def rms_vad_intervals(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    config: VADConfig | None = None,
) -> List[SpeechInterval]:
    """Detect speech intervals using short-frame RMS energy and merge nearby gaps."""
    cfg = config or VADConfig()
    if audio is None or len(audio) == 0:
        return []

    frame_len = max(1, int(sr * cfg.frame_ms / 1000))
    hop_len = max(1, int(sr * cfg.hop_ms / 1000))
    if len(audio) < frame_len:
        rms_val = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
        if rms_val >= cfg.threshold and (len(audio) / sr) >= (cfg.min_speech_ms / 1000.0):
            return [SpeechInterval(0.0, float(len(audio) / sr))]
        return []

    rms = librosa.feature.rms(
        y=audio.astype(np.float32),
        frame_length=frame_len,
        hop_length=hop_len,
        center=False,
    )[0]

    speech_mask = rms >= cfg.threshold
    raw: List[Tuple[float, float]] = []
    start_idx = None

    for i, is_speech in enumerate(speech_mask):
        if is_speech and start_idx is None:
            start_idx = i
        elif not is_speech and start_idx is not None:
            s_sec = start_idx * hop_len / sr
            e_sec = min(len(audio) / sr, (i * hop_len + frame_len) / sr)
            raw.append((s_sec, e_sec))
            start_idx = None

    if start_idx is not None:
        raw.append((start_idx * hop_len / sr, len(audio) / sr))

    min_sec = cfg.min_speech_ms / 1000.0
    raw = [(s, e) for s, e in raw if (e - s) >= min_sec]

    gap_sec = cfg.merge_gap_ms / 1000.0
    merged: List[List[float]] = []
    for s, e in raw:
        if not merged or (s - merged[-1][1]) > gap_sec:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)

    return [SpeechInterval(float(s), float(e)) for s, e in merged]


def split_long_intervals(
    intervals: List[SpeechInterval],
    max_sec: float = 30.0,
) -> List[SpeechInterval]:
    """Split intervals longer than max_sec into chunks <= max_sec preserving timestamps."""
    out: List[SpeechInterval] = []
    for iv in intervals:
        cur = iv.start
        while cur < iv.end - 1e-6:
            nxt = min(cur + max_sec, iv.end)
            out.append(SpeechInterval(float(cur), float(nxt)))
            cur = nxt
    return out

