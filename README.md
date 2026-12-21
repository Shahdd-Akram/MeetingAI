# MeetingAI — Intelligent Meeting Assistant

Speech Recognition Final Project: turn English meeting audio into a searchable, timestamped transcript with anonymous speaker labels. The desktop GUI supports baseline and fine-tuned Whisper, waveform and speaker turns, spectrogram, MFCCs, playback, search, speaker filtering, and TXT/JSON exports.

## Project modules

| Module | Deliverable |
|---|---|
| [M1 — Dataset & Audio Preparation](M1_Dataset_Preparation/) | AMI Meeting Corpus, 16 kHz mono clips, preprocessing, meeting-level train/validation/test splits |
| [M2 — Whisper Baseline](M2_Whisper_Baseline/) | Energy-based VAD, Whisper Small.en, transcription, baseline evaluation |
| [M3 — Whisper Fine-Tuning](M3_Whisper_FineTuning/) | LoRA training notebook, best adapter, processor, validation and matched held-out test results |
| [M4 — Diarization & GUI](M4_Diarization_GUI/) | ECAPA speaker embeddings, K-means, speaker-aligned transcription, evaluation and integrated GUI |

## Live inference pipeline

Audio input → 16 kHz mono preprocessing → RMS VAD → ECAPA-TDNN embeddings → K-means speaker clustering → speaker-boundary chunks (up to 30 seconds) → Whisper ASR (baseline or M3 LoRA) → timestamped, searchable transcript and exports.

## Quick start (Windows, NVIDIA GPU)

The tested local environment used Python 3.10, PyTorch and torchaudio 2.8.0 with CUDA 12.6. Install a compatible matched PyTorch pair for the target hardware if it differs. First launch requires internet access for base Whisper and ECAPA downloads. The trained LoRA adapter is already in this repository; it does not require retraining.

From a PowerShell window:

```powershell
git clone https://github.com/Shahdd-Akram/MeetingAI.git
cd MeetingAI
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 torchaudio==2.8.0+cu126
.\.venv\Scripts\python.exe -m pip install -r M4_Diarization_GUI\requirements.txt speechbrain==1.0.3
cd M4_Diarization_GUI
..\.venv\Scripts\python.exe gui_app.py
```

To load AMI samples or reproduce the dataset evaluation, first download and extract the prepared M1 package from the link in [M1 dataset instructions](M1_Dataset_Preparation/README.txt). Set the dataset directory to the folder that contains `test_clips.csv` and `audio_clips/` **before** launching the GUI:

```powershell
$env:MEETINGAI_DATASET_DIR = 'D:\path\to\MeetingAI_Team_Package'
..\.venv\Scripts\python.exe gui_app.py
```

The M3 checkpoint is discovered automatically at `M3_Whisper_FineTuning/results/best_adapter`. For a quick demo, select ES2004a, load a 60-second sample, select Fine-tuned Whisper Checkpoint and four speakers, then click Run MeetingAI Pipeline. Alternatively, upload a WAV/MP3 recording and specify 2–4 speakers.

## Evaluation

M1 uses 17,689 clips from 60 meetings: 12,803 train, 2,082 validation, and 2,804 held-out test clips. Entire meetings stay in the same split.

### Speech recognition (matched 2,804-clip held-out evaluation on Tesla T4)

| Metric | Whisper baseline retest | Fine-tuned LoRA |
|---|---:|---:|
| Mean per-clip WER | 46.61% | 17.98% |
| Corpus WER | 29.81% | 10.75% |
| Median per-clip WER | 33.33% | 4.55% |
| Total inference time | 896.35 s | 1122.79 s |

Lower WER is better. The fine-tuned model improves recognition accuracy at the cost of increased inference time. See [M3 comparison](M3_Whisper_FineTuning/results/model_comparison.csv) and [training history](M3_Whisper_FineTuning/results/training_history.csv).

### Speaker diarization (8 reconstructed held-out AMI meetings)

| Metric | Result |
|---|---:|
| Mean clip-level label-matched accuracy | 83.30% |
| Mean reference coverage agreement | 82.66% |
| Mean time-weighted agreement on covered reference speech | 98.33% |
| Mean diarization error rate (non-overlap) | 18.41% |

The diarization evaluation reconstructs non-overlapping test clips, computes VAD from audio and specifies four speakers. The 98.33% result is not overall diarization accuracy. Exported batch examples use precomputed M2/M3 transcripts; they do not measure the live GUI's end-to-end ASR performance. See [revised evaluation summary](M4_Diarization_GUI/outputs/integrated_v2/diarization_evaluation_summary.json) and [integration notes](M4_Diarization_GUI/INTEGRATION_NOTES.md).

## Verification and limitations

- Regression tests and actual baseline/LoRA model integration checks passed locally; evaluation ran on all eight held-out meetings.
- The GUI processed an AMI sample, displayed speaker turns and audio features, and exported text/JSON. Transcript search was also verified.
- Speaker labels are anonymous; the user supplies the number of speakers. Overlapping speech is not separated, and missed or ambiguous speaker coverage may be labeled Unknown. Arbitrary real-world meeting recordings have not been comprehensively benchmarked.
- Do not commit raw audio, virtual environments, base model cache or training resume state.

For reproduction, see [M4 integration notes](M4_Diarization_GUI/INTEGRATION_NOTES.md).