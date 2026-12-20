"""Whisper ASR transcription module supporting Baseline and Fine-tuned (full or LoRA) models."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .alignment import TranscriptSegment
from .config import DEFAULT_WHISPER_MODEL, HF_CACHE_DIR, TARGET_SAMPLE_RATE
from .vad import SpeechInterval


def normalize_text(text: str | None) -> str:
    """Normalize text consistently with Member 2's baseline evaluation."""
    s = str(text) if text is not None else ""
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def remove_boundary_repetition(
    previous_text: str,
    current_text: str,
    max_words: int = 10,
) -> str:
    """Remove overlapping word sequences repeated across consecutive chunk boundaries."""
    prev = normalize_text(previous_text)
    cur = normalize_text(current_text)
    if not prev or not cur:
        return cur

    prev_words = prev.split()
    cur_words = cur.split()

    max_k = min(max_words, len(prev_words), len(cur_words))
    for k in range(max_k, 0, -1):
        if prev_words[-k:] == cur_words[:k]:
            return " ".join(cur_words[k:]).strip()
    return cur


@dataclass
class ASRResult:
    segments: List[TranscriptSegment]
    processing_time_sec: float
    model_label: str


class WhisperTranscriber:
    """Wrapper for openai/whisper-small.en baseline or local fine-tuned / LoRA checkpoint."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded_key: Optional[str] = None
        self._processor = None
        self._model = None

    def load_model(
        self,
        mode: str = "baseline",
        finetuned_path: str | Path | None = None,
    ) -> str:
        """
        Load either the baseline openai/whisper-small.en checkpoint or a fine-tuned
        local checkpoint (supports both full checkpoints and PEFT/LoRA adapters).
        """
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if mode == "finetuned":
            if not finetuned_path:
                raise ValueError(
                    "Fine-tuned mode selected, but no fine-tuned checkpoint folder was provided."
                )
            ckpt_dir = Path(finetuned_path)
            if not ckpt_dir.exists():
                raise FileNotFoundError(
                    f"Fine-tuned checkpoint directory does not exist: {ckpt_dir}"
                )
            cache_key = f"finetuned::{ckpt_dir.resolve()}"
            if self._loaded_key == cache_key and self._model is not None:
                return f"Fine-tuned ({ckpt_dir.name})"

            adapter_cfg = ckpt_dir / "adapter_config.json"
            if adapter_cfg.exists():
                from peft import PeftModel

                cfg_data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
                base_name = cfg_data.get("base_model_name_or_path") or DEFAULT_WHISPER_MODEL
                if base_name != DEFAULT_WHISPER_MODEL:
                    raise ValueError(f"M3 adapter must target {DEFAULT_WHISPER_MODEL}; found {base_name}")
                if not (ckpt_dir / "adapter_model.safetensors").is_file():
                    raise FileNotFoundError("Missing M3 adapter_model.safetensors")

                proc_src = str(ckpt_dir) if (ckpt_dir / "preprocessor_config.json").exists() else base_name
                self._processor = WhisperProcessor.from_pretrained(
                    proc_src, cache_dir=str(HF_CACHE_DIR)
                )
                base_model = WhisperForConditionalGeneration.from_pretrained(
                    base_name, cache_dir=str(HF_CACHE_DIR)
                )
                self._model = PeftModel.from_pretrained(base_model, str(ckpt_dir))
            else:
                proc_src = str(ckpt_dir) if (ckpt_dir / "preprocessor_config.json").exists() else DEFAULT_WHISPER_MODEL
                self._processor = WhisperProcessor.from_pretrained(
                    proc_src, cache_dir=str(HF_CACHE_DIR)
                )
                self._model = WhisperForConditionalGeneration.from_pretrained(str(ckpt_dir))

            self._model = self._model.to(self.device)
            self._model.eval()
            self._loaded_key = cache_key
            return f"Fine-tuned ({ckpt_dir.name})"

        cache_key = f"baseline::{DEFAULT_WHISPER_MODEL}"
        if self._loaded_key == cache_key and self._model is not None:
            return f"Baseline ({DEFAULT_WHISPER_MODEL})"

        self._processor = WhisperProcessor.from_pretrained(
            DEFAULT_WHISPER_MODEL, cache_dir=str(HF_CACHE_DIR)
        )
        self._model = WhisperForConditionalGeneration.from_pretrained(
            DEFAULT_WHISPER_MODEL, cache_dir=str(HF_CACHE_DIR)
        )
        self._model = self._model.to(self.device)
        self._model.eval()
        self._loaded_key = cache_key
        return f"Baseline ({DEFAULT_WHISPER_MODEL})"

    def transcribe_chunk(self, chunk: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
        if self._processor is None or self._model is None:
            raise RuntimeError("Whisper model not loaded. Call load_model() first.")
        inputs = self._processor(chunk, sampling_rate=sr, return_attention_mask=True, return_tensors="pt")
        input_features = inputs.input_features.to(self.device)
        with torch.inference_mode():
            predicted_ids = self._model.generate(input_features, attention_mask=inputs.attention_mask.to(self.device), do_sample=False, num_beams=1)
        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return text.strip()

    def transcribe_intervals(
        self,
        audio: np.ndarray,
        chunks: List[SpeechInterval],
        sr: int = TARGET_SAMPLE_RATE,
        mode: str = "baseline",
        finetuned_path: str | Path | None = None,
        progress_cb=None,
        deduplicate_boundaries: bool = True,
    ) -> ASRResult:
        """Transcribe speech chunks preserving global timestamps and removing boundary repeats."""
        model_label = self.load_model(mode=mode, finetuned_path=finetuned_path)
        segments: List[TranscriptSegment] = []
        previous_text = ""
        total_time = 0.0

        total_chunks = len(chunks)
        for idx, chunk_iv in enumerate(chunks, start=1):
            a = max(0, int(round(chunk_iv.start * sr)))
            b = min(len(audio), int(round(chunk_iv.end * sr)))
            chunk_audio = audio[a:b]
            if len(chunk_audio) == 0:
                continue

            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw_text = self.transcribe_chunk(chunk_audio, sr=sr)
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
            total_time += time.perf_counter() - t0

            cleaned = remove_boundary_repetition(previous_text, raw_text) if deduplicate_boundaries else normalize_text(raw_text)
            if cleaned:
                segments.append(
                    TranscriptSegment(
                        start=float(chunk_iv.start),
                        end=float(chunk_iv.end),
                        text=cleaned,
                        language="en",
                    )
                )
                previous_text = cleaned

            if progress_cb is not None:
                progress_cb(idx, total_chunks)

        return ASRResult(
            segments=segments,
            processing_time_sec=float(total_time),
            model_label=model_label,
        )

