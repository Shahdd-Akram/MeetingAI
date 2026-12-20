# MeetingAI — Member 4: Speaker Diarization, Alignment & Integrated GUI

## Team Module Ownership (Member 4)
- **Speaker Diarization (`meetingai/diarization.py`)**:
  - Uses frozen **`speechbrain/spkrec-ecapa-voxceleb`** (`EncoderClassifier`, `eval()`, `requires_grad_(False)`).
  - Extracts speaker embeddings over short speech windows (`1.5s` window, `0.75s` hop) within VAD speech intervals.
  - Applies **L2 normalization** and **`scikit-learn` K-means** clustering (`2–4` user-selected speakers).
  - Merges adjacent speaker turns and assigns anonymous labels (`Speaker 1`, `Speaker 2`, ...) in order of appearance.
- **Transcript Alignment (`meetingai/alignment.py`)**:
  - Runs diarization before ASR and splits each VAD interval at estimated speaker boundaries, then recognizes each ≤30-second speaker-conditioned chunk and assigns its label. Uncovered intervals are marked Unknown.
- **Integrated Pipeline & Evaluation (`meetingai/pipeline.py`, `meetingai/evaluation.py`, `run_evaluation.py`)**:
  - Connects Member 1's audio preprocessing, Member 2's energy-based RMS VAD + `openai/whisper-small.en` baseline, Member 3's fine-tuned / LoRA Whisper checkpoint, and Member 4's diarization + alignment. Non-overlapping speaker chunks retain genuine repeated words.
  - Evaluates speaker turns on all 8 reconstructed held-out AMI test meetings (`ES2004a–d`, `ES2014a–d`) using audio-derived VAD and Hungarian label matching, reporting agreement and non-overlap DER. See `INTEGRATION_NOTES.md` for protocol limitations.
- **Desktop GUI (`gui_app.py`)**:
  - Upload **WAV/MP3** files or load a sample from the 8 AMI test meetings.
  - Audio playback (**Play / Pause-Resume / Stop**, clickable transcript timestamps, live playhead).
  - Visualizations: **Normalized Waveform + Speaker Turn spans**, **STFT Spectrogram**, and **13 MFCCs**.
  - Select speaker count (**2–4**), Whisper model (**Baseline `openai/whisper-small.en`** or **Fine-tuned checkpoint folder**, full or LoRA), and VAD threshold.
  - **Searchable transcript** with speaker filter and **TXT / JSON export**.
  - Handles **invalid/corrupted audio files** and **empty/silent speech** gracefully.

## Disk Safety
Downloaded HuggingFace and SpeechBrain weights are cached in the module's `model_cache/` (or an existing compatible sibling cache). Do not commit cache or dataset files.

## Overlapping Speech Handling & Limitation
> Simultaneous speech separation is not performed. Speech is split at estimated speaker boundaries before transcription, but short turns and imperfect clustering may still cause attribution errors.

## Setup & Run Instructions
See `INTEGRATION_NOTES.md` for M1/M3 local path setup and release checks. The revised implementation passed real-model integration with M3, and the eight-meeting evaluation is in outputs/integrated_v2. The reconstructed non-overlapping protocol produced mean DER 18.41%, clip-level accuracy 83.30%, covered-time agreement 98.33%, and reference coverage agreement 82.66%. These are not overlapping-speech or full live-ASR benchmark scores.

1. Install dependencies in a compatible Python virtual environment:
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
4. Run automated unit & end-to-end verification tests (the latter requires dataset and M3 adapter):
   ```powershell
   python -m unittest test_speaker_chunks -v
   python test_member4.py
   python test_integrated_m3.py
   ```

