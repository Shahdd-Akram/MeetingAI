"""Configuration and path management for MeetingAI Member 4 modules."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MEMBER4_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = MEMBER4_DIR.parent


def _resolve_existing(*candidates: Path, default: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return default


# Keep model caches inside local folder (or reuse sibling project/Member4_Diarization_GUI cache on D:\)
_SIBLING_CACHE = PROJECT_ROOT.parent / "project" / "Member4_Diarization_GUI" / "model_cache"
MODEL_CACHE_DIR = _SIBLING_CACHE if _SIBLING_CACHE.exists() else (MEMBER4_DIR / "model_cache")
HF_CACHE_DIR = MODEL_CACHE_DIR / "huggingface"
SPEECHBRAIN_CACHE_DIR = MODEL_CACHE_DIR / "speechbrain_ecapa"
OUTPUTS_DIR = MEMBER4_DIR / "outputs"
M3_RESULTS_DIR = Path(os.environ.get("MEETINGAI_M3_RESULTS_DIR", str(PROJECT_ROOT / "M3_Whisper_FineTuning" / "results")))
M3_ADAPTER_DIR = M3_RESULTS_DIR / "best_adapter"

MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
SPEECHBRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Direct HuggingFace / Torch caches away from C:\ before importing transformers or speechbrain
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_DIR / "transformers"))
os.environ.setdefault("TORCH_HOME", str(MODEL_CACHE_DIR / "torch"))

DEFAULT_WHISPER_MODEL = "openai/whisper-small.en"
DEFAULT_ECAPA_MODEL = "speechbrain/spkrec-ecapa-voxceleb"

TARGET_SAMPLE_RATE = 16000
MAX_CHUNK_SECONDS = 30.0

TEST_CLIPS_CSV = _resolve_existing(
    Path(os.environ["MEETINGAI_DATASET_DIR"]) / "test_clips.csv" if os.environ.get("MEETINGAI_DATASET_DIR") else PROJECT_ROOT / "MeetingAI_Team_Package" / "test_clips.csv",
    PROJECT_ROOT / "test_clips.csv",
    PROJECT_ROOT / "M1_Dataset_Preparation" / "test_clips.csv",
    PROJECT_ROOT.parent / "project" / "test_clips.csv",
    default=PROJECT_ROOT / "test_clips.csv",
)
BASELINE_RESULTS_CSV = _resolve_existing(
    PROJECT_ROOT / "whisper_baseline_test_results.csv",
    PROJECT_ROOT / "M2_Whisper_Baseline" / "whisper_baseline_test_results.csv",
    PROJECT_ROOT.parent / "project" / "whisper_baseline_test_results.csv",
    default=PROJECT_ROOT / "whisper_baseline_test_results.csv",
)
BASELINE_TRANSCRIPT_CSV = _resolve_existing(
    PROJECT_ROOT / "whisper_baseline_timestamped_transcript.csv",
    PROJECT_ROOT / "M2_Whisper_Baseline" / "whisper_baseline_timestamped_transcript.csv",
    PROJECT_ROOT.parent / "project" / "whisper_baseline_timestamped_transcript.csv",
    default=PROJECT_ROOT / "whisper_baseline_timestamped_transcript.csv",
)
BASELINE_SUMMARY_JSON = _resolve_existing(
    PROJECT_ROOT / "whisper_baseline_summary-1.json",
    PROJECT_ROOT / "M2_Whisper_Baseline" / "whisper_baseline_summary-1.json",
    PROJECT_ROOT.parent / "project" / "whisper_baseline_summary-1.json",
    default=PROJECT_ROOT / "whisper_baseline_summary-1.json",
)
AUDIO_PACKAGE_DIR = _resolve_existing(
    Path(os.environ["MEETINGAI_DATASET_DIR"]) if os.environ.get("MEETINGAI_DATASET_DIR") else PROJECT_ROOT / "MeetingAI_Team_Package",
    PROJECT_ROOT / "MeetingAI_Team_Package",
    PROJECT_ROOT / "M1_Dataset_Preparation" / "MeetingAI_Team_Package",
    PROJECT_ROOT.parent / "project" / "MeetingAI_Team_Package",
    default=PROJECT_ROOT / "MeetingAI_Team_Package",
)


@dataclass
class VADConfig:
    frame_ms: int = 30
    hop_ms: int = 15
    threshold: float = 0.003
    min_speech_ms: int = 60
    merge_gap_ms: int = 500
    max_chunk_sec: float = MAX_CHUNK_SECONDS


@dataclass
class DiarizationConfig:
    num_speakers: int = 2
    window_sec: float = 1.5
    hop_sec: float = 0.75
    min_window_sec: float = 0.5
    merge_gap_sec: float = 0.4
    random_state: int = 42


OVERLAPPING_SPEECH_LIMITATION = (
    "VAD speech is split at estimated speaker boundaries before Whisper transcription. "
    "Simultaneous speech is not separated, and short turns or inaccurate clustering can "
    "still cause speaker attribution errors. Uncovered speech is labeled Unknown."
)

