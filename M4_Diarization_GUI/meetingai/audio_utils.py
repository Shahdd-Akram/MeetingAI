"""Audio loading, validation, acoustic feature extraction, and Windows playback."""

from __future__ import annotations

import ctypes
import os
import tempfile
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

from .config import TARGET_SAMPLE_RATE


class InvalidAudioError(ValueError):
    """Raised when an audio file is missing, unreadable, corrupted, or empty."""


@dataclass
class LoadedAudio:
    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    source_path: str
    playback_wav_path: str


def load_and_normalize_audio(
    file_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    temp_dir: str | Path | None = None,
) -> LoadedAudio:
    """Load WAV/MP3/etc. as mono 16 kHz float32, peak-normalized, and validate."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise InvalidAudioError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise InvalidAudioError(f"Audio file is empty (0 bytes): {path.name}")

    try:
        audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if orig_sr != target_sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    except Exception:
        try:
            audio, _ = librosa.load(str(path), sr=target_sr, mono=True)
        except Exception as exc:
            raise InvalidAudioError(
                f"Could not decode audio file '{path.name}': {exc}"
            ) from exc

    if audio is None or len(audio) == 0:
        raise InvalidAudioError(f"Audio file contains 0 samples: {path.name}")

    audio = np.asarray(audio, dtype=np.float32)
    if not np.all(np.isfinite(audio)):
        raise InvalidAudioError(f"Audio contains NaN or infinite values: {path.name}")

    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio / peak

    duration_sec = float(len(audio) / target_sr)
    if duration_sec < 0.05:
        raise InvalidAudioError(
            f"Audio duration ({duration_sec:.3f}s) is too short to process."
        )

    # Create a clean PCM16 WAV copy for reliable cross-format playback (MP3/WAV)
    playback_dir = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir()) / "meetingai_playback"
    playback_dir.mkdir(parents=True, exist_ok=True)
    playback_wav = playback_dir / f"{path.stem}_{uuid.uuid4().hex[:8]}.wav"
    sf.write(str(playback_wav), audio, target_sr, subtype="PCM_16")

    return LoadedAudio(
        samples=audio,
        sample_rate=target_sr,
        duration_sec=duration_sec,
        source_path=str(path),
        playback_wav_path=str(playback_wav),
    )


def compute_spectrogram_db(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_fft: int = 512,
    hop_length: int = 160,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (times, freqs, spectrogram_db) for plotting."""
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    spec_db = librosa.amplitude_to_db(np.abs(stft) + 1e-10, ref=np.max)
    times = librosa.frames_to_time(np.arange(spec_db.shape[1]), sr=sr, hop_length=hop_length)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return times, freqs, spec_db


def compute_mfcc(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = 13,
    hop_length: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (times, mfccs) with 13 coefficients for visualization."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    times = librosa.frames_to_time(np.arange(mfccs.shape[1]), sr=sr, hop_length=hop_length)
    return times, mfccs


def save_wav_pcm16(path: str | Path, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> None:
    """Write float32 mono waveform to PCM16 WAV using standard library wave."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class WindowsAudioPlayer:
    """Lightweight Windows MCI audio player supporting Play/Pause/Resume/Stop/Seek."""

    def __init__(self) -> None:
        self._alias = f"meetingai_{uuid.uuid4().hex[:8]}"
        self._loaded_path: str | None = None
        self._is_playing = False
        self._is_paused = False
        self._winmm = ctypes.windll.winmm if os.name == "nt" else None

    def _mci(self, cmd: str) -> tuple[int, str]:
        if self._winmm is None:
            return 0, ""
        buf = ctypes.create_unicode_buffer(512)
        err = self._winmm.mciSendStringW(cmd, buf, 511, 0)
        return int(err), buf.value

    def load(self, audio_path: str | Path) -> None:
        self.close()
        p = str(Path(audio_path).resolve())
        err, _ = self._mci(f'open "{p}" type waveaudio alias {self._alias}')
        if err != 0:
            # Fallback without explicit type (handles mp3/other formats too)
            err, _ = self._mci(f'open "{p}" alias {self._alias}')
        if err == 0:
            self._mci(f"set {self._alias} time format milliseconds")
            self._loaded_path = p
            self._is_playing = False
            self._is_paused = False

    def play(self, start_sec: float = 0.0) -> None:
        if not self._loaded_path:
            return
        start_ms = max(0, int(start_sec * 1000))
        self._mci(f"play {self._alias} from {start_ms}")
        self._is_playing = True
        self._is_paused = False

    def pause_or_resume(self) -> bool:
        if not self._loaded_path:
            return False
        if self._is_playing and not self._is_paused:
            self._mci(f"pause {self._alias}")
            self._is_paused = True
            return False
        if self._is_paused:
            self._mci(f"resume {self._alias}")
            self._is_paused = False
            self._is_playing = True
            return True
        self.play(0.0)
        return True

    def stop(self) -> None:
        if not self._loaded_path:
            return
        self._mci(f"stop {self._alias}")
        self._mci(f"seek {self._alias} to start")
        self._is_playing = False
        self._is_paused = False

    def get_position_sec(self) -> float:
        if not self._loaded_path:
            return 0.0
        err, val = self._mci(f"status {self._alias} position")
        if err == 0 and val.isdigit():
            return int(val) / 1000.0
        return 0.0

    def is_active(self) -> bool:
        if not self._loaded_path:
            return False
        err, mode = self._mci(f"status {self._alias} mode")
        if err == 0:
            return mode.strip().lower() == "playing"
        return False

    def close(self) -> None:
        if self._loaded_path:
            self._mci(f"stop {self._alias}")
            self._mci(f"close {self._alias}")
            self._loaded_path = None
            self._is_playing = False
            self._is_paused = False

