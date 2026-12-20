# M3 - Whisper Fine-tuning (LoRA)

## Training
Base model: openai/whisper-small.en. Train only LoRA adapters on M1's AMI training split; select the best checkpoint using validation corpus WER. The test split is held out until final evaluation. Two epochs completed on a Tesla T4.

| Metric | Baseline retest | LoRA fine-tuned |
|---|---:|---:|
| Mean per-clip WER | 46.61% | 17.98% |
| Corpus WER | 29.81% | 10.75% |
| Median per-clip WER | 33.33% | 4.55% |
| Total processing time on T4 | 896.35 s | 1122.79 s |

Both models evaluated on the same 2,804 test clips with matched preprocessing and decoding. Lower WER is better. Validation corpus WER improved from 10.68% (epoch 1) to 10.46% (epoch 2).

## Reproduce
1. Obtain the M1 MeetingAI_Team_Package.zip using the dataset instructions and place it in Google Drive.
2. Open MeetingAI_M3_Whisper_LoRA.ipynb in Colab, select GPU runtime, and set ZIP_PATH and OUT as needed.
3. Run training and evaluation. The supplied results/best_adapter contains the trained LoRA adapter and processor; the Whisper base weights are downloaded separately.
4. M4 automatically looks for results/best_adapter in this module. Follow M4_Diarization_GUI/INTEGRATION_NOTES.md for local inference.

Results contain training history/config, matched test summaries, predictions and timestamped transcripts. The local training-resume state and redundant last adapter are intentionally excluded.