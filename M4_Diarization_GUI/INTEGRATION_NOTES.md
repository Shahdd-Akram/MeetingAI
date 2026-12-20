# M4 integration revision

This revision builds on M4's merged GUI. It performs energy VAD, frozen ECAPA speaker embeddings (K-means, user-specified 2–4 speakers), then splits speech at diarized speaker changes **before** ASR. This avoids attributing an entire 30-second multi-speaker chunk to a single speaker. Unknown coverage is labeled Unknown; simultaneous speech separation remains unsupported.

## Local setup (Windows PowerShell)

Use a Python 3.10 or 3.11 virtual environment with compatible, matched torch/torchaudio builds for your GPU (or CPU). Install `requirements.txt` in that environment. M3 uses the same Transformers/PEFT versions as the Colab training notebook. Model downloads require network access on first use.

Place the extracted M1 package and M3 result folder on your disk. Set the paths before launching:

```powershell
$env:MEETINGAI_DATASET_DIR = 'D:\path\to\MeetingAI_Team_Package'
$env:MEETINGAI_M3_RESULTS_DIR = 'D:\path\to\MeetingAI_M3\results'
python -m unittest test_speaker_chunks -v
python test_integrated_m3.py
python run_evaluation.py
python gui_app.py
```

The results folder must contain `best_adapter/adapter_config.json`, `best_adapter/adapter_model.safetensors`, processor files, `whisper_baseline_retest_summary.json`, `whisper_finetuned_summary.json`, and `whisper_finetuned_timestamped_transcript.csv`. The GUI can browse to the adapter folder manually. The baseline historical M2 summary and baseline timestamped transcript are auto-discovered using the standard repository paths; copy them to the repo's M2 folder if not already there.

## Evaluation and release gate

The revised diarization evaluation reconstructs the 8 M1 non-overlapping held-out test meetings with silence in missing portions, computes VAD from the reconstructed waveform, and uses a specified four speakers. Reference labels are used only for scoring and timeline reconstruction, not to provide VAD boundaries. Reports are written into `outputs/integrated_v2` separately from earlier reference-boundary metrics. The reported DER assumes non-overlapping reference/predicted turns and includes missed speech, false alarm, and speaker confusion. It does not establish overlapping-speech performance on authentic full recordings. Precomputed M2/M3 clip transcript exports are distinct from live GUI ASR.

For reproduction, run `test_integrated_m3.py` with the actual adapter, evaluate all eight meetings, launch the GUI, upload a real multi-speaker WAV/MP3, play and seek, select both modes, search, export TXT/JSON, and check that speaker labels and text/time boundaries remain consistent. Actual results on December 20-21, 2026: regression tests, two-speaker real-model smoke tests (baseline and LoRA), eight-meeting evaluation, and GUI sample processing, waveform, spectrogram, MFCCs, search and export were verified. The live GUI was tested on a reconstructed AMI sample; arbitrary real-world recordings and overlapping speech remain unverified.

The M3 best LoRA adapter is shipped under M3_Whisper_FineTuning/results/best_adapter; base-model downloads, raw audio, caches, and virtual environments are not committed. Earlier M4 output folders are historical; use outputs/integrated_v2 for the revised evaluation.
