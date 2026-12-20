"""Speaker Diarization using frozen speechbrain/spkrec-ecapa-voxceleb + L2 norm + K-means."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from .alignment import SpeakerTurn
from .config import (
    DEFAULT_ECAPA_MODEL,
    DiarizationConfig,
    SPEECHBRAIN_CACHE_DIR,
    TARGET_SAMPLE_RATE,
)
from .vad import SpeechInterval


@dataclass
class DiarizationResult:
    turns: List[SpeakerTurn]
    window_assignments: List[Tuple[float, float, str]]
    num_windows: int
    effective_num_speakers: int
    embeddings_normalized: np.ndarray


class ECAPASpeakerDiarizer:
    """
    Frozen ECAPA-TDNN speaker embedding extractor + L2 normalization + K-means clustering.
    """

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._classifier = None

    def load_model(self) -> None:
        if self._classifier is not None:
            return

        # Compatibility shim if torchaudio >= 2.9 removed list_audio_backends
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        classifier = EncoderClassifier.from_hparams(
            source=DEFAULT_ECAPA_MODEL,
            savedir=str(SPEECHBRAIN_CACHE_DIR),
            run_opts={"device": self.device},
            local_strategy=LocalStrategy.COPY,
        )
        # Explicitly freeze all parameters (no speaker model training required)
        classifier.eval()
        for param in classifier.parameters():
            param.requires_grad_(False)
        self._classifier = classifier

    @staticmethod
    def build_speech_windows(
        speech_intervals: Sequence[SpeechInterval],
        audio_duration: float,
        config: DiarizationConfig,
    ) -> List[Tuple[float, float]]:
        """Slice VAD speech intervals into short overlapping windows (e.g. 1.5s, hop 0.75s)."""
        windows: List[Tuple[float, float]] = []
        win = max(0.5, float(config.window_sec))
        hop = max(0.25, float(config.hop_sec))
        min_win = max(0.25, float(config.min_window_sec))

        for iv in speech_intervals:
            s = max(0.0, float(iv.start))
            e = min(audio_duration, float(iv.end))
            dur = e - s
            if dur <= 0.0:
                continue
            if dur <= win:
                if dur >= min_win:
                    windows.append((s, e))
                continue

            cur = s
            while cur < e:
                end = min(cur + win, e)
                if (end - cur) >= min_win:
                    windows.append((float(cur), float(end)))
                if end >= e:
                    break
                cur += hop

        # Fallback: if all speech intervals were shorter than min_win, keep the longest ones
        if not windows and speech_intervals:
            for iv in speech_intervals:
                if iv.duration > 0.05:
                    windows.append((float(iv.start), float(iv.end)))

        return windows

    def extract_embeddings(
        self,
        audio: np.ndarray,
        windows: Sequence[Tuple[float, float]],
        sr: int = TARGET_SAMPLE_RATE,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract frozen ECAPA-TDNN embeddings and return L2-normalized vectors (N, 192)."""
        if not windows:
            return np.zeros((0, 192), dtype=np.float32)

        self.load_model()
        assert self._classifier is not None

        min_samples = int(0.35 * sr)
        raw_embeddings: List[np.ndarray] = []

        # Group or pad per batch cleanly
        for i in range(0, len(windows), batch_size):
            batch_wins = windows[i : i + batch_size]
            clips: List[torch.Tensor] = []
            lengths: List[int] = []
            for s, e in batch_wins:
                a = max(0, int(round(s * sr)))
                b = min(len(audio), int(round(e * sr)))
                seg = audio[a:b].astype(np.float32)
                if len(seg) < min_samples:
                    seg = np.pad(seg, (0, min_samples - len(seg)), mode="constant")
                clips.append(torch.from_numpy(seg))
                lengths.append(len(seg))

            max_len = max(lengths)
            padded = torch.zeros((len(clips), max_len), dtype=torch.float32)
            wav_lens = torch.zeros((len(clips),), dtype=torch.float32)
            for j, (clip, length) in enumerate(zip(clips, lengths)):
                padded[j, :length] = clip
                wav_lens[j] = float(length) / float(max_len)

            padded = padded.to(self.device)
            wav_lens = wav_lens.to(self.device)
            with torch.inference_mode():
                emb = self._classifier.encode_batch(padded, wav_lens=wav_lens)
                emb_np = emb.squeeze(1).detach().cpu().numpy()
                if emb_np.ndim == 1:
                    emb_np = emb_np[None, :]
                raw_embeddings.append(emb_np)

        stacked = np.vstack(raw_embeddings).astype(np.float32)
        return normalize(stacked, norm="l2", axis=1)

    @staticmethod
    def _windows_to_merged_turns(
        windows: Sequence[Tuple[float, float]],
        labels: Sequence[int],
        merge_gap_sec: float,
    ) -> Tuple[List[SpeakerTurn], List[Tuple[float, float, str]]]:
        """
        Convert overlapping clustered windows into non-overlapping chronological turns,
        merge adjacent turns with the same speaker, and assign anonymous labels
        (Speaker 1, Speaker 2, ...) in order of first appearance.
        """
        if not windows:
            return [], []

        # Order by start time
        order = sorted(range(len(windows)), key=lambda idx: (windows[idx][0], windows[idx][1]))
        ordered_wins = [windows[idx] for idx in order]
        ordered_raw_labels = [int(labels[idx]) for idx in order]

        # Deterministic anonymous speaker naming by first appearance
        cluster_to_name: Dict[int, str] = {}
        for cid in ordered_raw_labels:
            if cid not in cluster_to_name:
                cluster_to_name[cid] = f"Speaker {len(cluster_to_name) + 1}"

        window_assignments = [
            (float(s), float(e), cluster_to_name[cid])
            for (s, e), cid in zip(ordered_wins, ordered_raw_labels)
        ]

        # Resolve window overlaps cleanly by splitting overlap midpoints when speaker changes
        resolved: List[List[object]] = []
        for s, e, spk in window_assignments:
            if not resolved:
                resolved.append([s, e, spk])
                continue
            prev_s, prev_e, prev_spk = resolved[-1]
            if spk == prev_spk and (s - float(prev_e)) <= merge_gap_sec:
                resolved[-1][1] = max(float(prev_e), e)
            elif s < float(prev_e):
                mid = 0.5 * (s + float(prev_e))
                resolved[-1][1] = max(float(prev_s), mid)
                if e > mid:
                    resolved.append([mid, e, spk])
            else:
                resolved.append([s, e, spk])

        turns = [
            SpeakerTurn(speaker=str(spk), start=float(s), end=float(e))
            for s, e, spk in resolved
            if float(e) > float(s)
        ]
        return turns, window_assignments

    def diarize(
        self,
        audio: np.ndarray,
        speech_intervals: Sequence[SpeechInterval],
        sr: int = TARGET_SAMPLE_RATE,
        config: DiarizationConfig | None = None,
    ) -> DiarizationResult:
        """Run frozen ECAPA-TDNN + L2 normalization + K-means diarization."""
        cfg = config or DiarizationConfig()
        requested_k = max(2, min(4, int(cfg.num_speakers)))
        audio_duration = float(len(audio) / sr) if len(audio) else 0.0

        windows = self.build_speech_windows(speech_intervals, audio_duration, cfg)
        if not windows:
            return DiarizationResult(
                turns=[],
                window_assignments=[],
                num_windows=0,
                effective_num_speakers=0,
                embeddings_normalized=np.zeros((0, 192), dtype=np.float32),
            )

        emb_norm = self.extract_embeddings(audio, windows, sr=sr)
        effective_k = min(requested_k, len(emb_norm))

        if effective_k <= 1:
            cluster_labels = np.zeros((len(emb_norm),), dtype=int)
        else:
            kmeans = KMeans(
                n_clusters=effective_k,
                random_state=cfg.random_state,
                n_init=10,
            )
            cluster_labels = kmeans.fit_predict(emb_norm)

        turns, win_assignments = self._windows_to_merged_turns(
            windows=windows,
            labels=cluster_labels.tolist(),
            merge_gap_sec=cfg.merge_gap_sec,
        )

        return DiarizationResult(
            turns=turns,
            window_assignments=win_assignments,
            num_windows=len(windows),
            effective_num_speakers=len({turn.speaker for turn in turns}),
            embeddings_normalized=emb_norm,
        )

