# MeetingAI — Member 4: Speaker Diarization, Alignment & Integrated GUI

## Team Module Ownership (Member 4)
- **Speaker Diarization (`meetingai/diarization.py`)**:
  - Uses frozen **`speechbrain/spkrec-ecapa-voxceleb`** (`EncoderClassifier`, `eval()`, `requires_grad_(False)`).
  - Extracts speaker embeddings over short speech windows (`1.5s` window, `0.75s` hop) within VAD speech intervals.
  - Applies **L2 normalization** and **`scikit-learn` K-means** clustering (`2–4` user-selected speakers).
  - Merges adjacent speaker turns and assigns anonymous labels (`Speaker 1`, `Speaker 2`, ...) in order of appearance.
- **Transcript Alignment (`meetingai/alignment.py`)**:
  - Aligns Whisper ASR segments with diarized speaker turns via **maximum timestamp overlap** (falling back to nearest turn on zero overlap) while preserving strict chronological order.
- **Integrated Pipeline & Evaluation (`meetingai/pipeline.py`, `meetingai/evaluation.py`, `run_evaluation.py`)**:
  - Connects Member 1's audio preprocessing, Member 2's energy-based RMS VAD + `openai/whisper-small.en` baseline (and boundary repetition removal), Member 3's fine-tuned / LoRA Whisper checkpoint support, and Member 4's diarization + alignment.
  - Evaluates speaker turns on all 8 held-out AMI test meetings (`ES2004a–d`, `ES2014a–d`) using optimal **Hungarian label-matched agreement** (`scipy.optimize.linear_sum_assignment`).
- **Desktop GUI (`gui_app.py`)**:
  - Upload **WAV/MP3** files or load a sample from the 8 AMI test meetings.
  - Audio playback (**Play / Pause-Resume / Stop**, clickable transcript timestamps, live playhead).
  - Visualizations: **Normalized Waveform + Speaker Turn spans**, **STFT Spectrogram**, and **13 MFCCs**.
  - Select speaker count (**2–4**), Whisper model (**Baseline `openai/whisper-small.en`** or **Fine-tuned checkpoint folder**, full or LoRA), and VAD threshold.
  - **Searchable transcript** with speaker filter and **TXT / JSON export**.
  - Handles **invalid/corrupted audio files** and **empty/silent speech** gracefully.

## Disk Safety
All downloaded HuggingFace & SpeechBrain model weights are cached inside `model_cache/` on `D:\` (configured automatically in `meetingai/config.py`), keeping `C:\` clean.

## Overlapping Speech Handling & Limitation
> Simultaneous speech separation is not performed: each time segment is assigned to the single dominant speaker cluster with maximum timestamp overlap. When multiple speakers talk simultaneously, the transcript reflects the dominant or mixed ASR output under one speaker label.

## Setup & Run Instructions
1. Install dependencies (already installed in active Python 3.10 environment):
   ```powershell
   pip install -r requirements.txt
   ```
2. Launch the integrated MeetingAI Desktop GUI:
   ```powershell
   python gui_app.py
   ```
3. Run the speaker diarization evaluation across the 8 AMI test meetings (`ES2004a–d`, `ES2014a–d`):
   ```powershell
   python run_evaluation.py
   ```
4. Run automated unit & end-to-end verification tests:
   ```powershell
   python test_member4.py
   ```
