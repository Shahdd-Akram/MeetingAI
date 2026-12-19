
# MeetingAI - Dataset & Audio Preparation

## 1. Dataset
Dataset: AMI Meeting Corpus
Selected recordings: ES2002 to ES2016
Total recordings: 60
Speakers: A, B, C, D

## 2. Audio Clips
Total clips: 17,689
Format: WAV
Sample Rate: 16,000 Hz
Channels: Mono
Maximum clip duration: 30 seconds

## 3. Dataset Splits

Training:
- 12,803 clips
- 44 recordings

Validation:
- 2,082 clips
- 8 recordings

Testing:
- 2,804 clips
- 8 recordings

Meetings are kept within the same split to prevent data leakage.

## 4. Files

- all_clips.csv: Complete clip metadata.
- train_clips.csv: Training metadata.
- validation_clips.csv: Validation metadata.
- test_clips.csv: Testing metadata.
- audio_clips/: WAV audio files.

## 5. CSV Columns

- clip_id: Unique clip identifier.
- meeting_id: Meeting identifier.
- speaker: Speaker ID.
- start: Start timestamp in seconds.
- end: End timestamp in seconds.
- duration: Clip duration in seconds.
- text: Reference transcription.
- audio_path: Relative path to the WAV file.
- num_words: Number of timed words in the clip.
- split: Dataset split.

## 6. Audio Preprocessing

- Converted stereo recordings to mono where necessary.
- Sample rate: 16 kHz.
- Peak amplitude normalization.
- Original audio timeline preserved.

## 7. Validation

All 17,689 clips passed validation:
- No missing audio files.
- No invalid audio files.
- No clips longer than 30 seconds.
- All clips are mono.
- All clips have a 16 kHz sample rate.

## 8. Audio Visualization

Waveform, Spectrogram, and 13 MFCC coefficients
were generated as sample audio visualizations.

## 9. Audio File Structure

audio_clips/
    ES2002a/
        ES2002a_A_0001.wav
        ES2002a_A_0002.wav
    ES2002b/
    ...

Use the relative audio_path column in the CSV files
to locate each clip after extracting the package.


## 10. Dataset Download

Download the prepared dataset (2.17 GB):
[Google Drive Link]https://drive.google.com/drive/folders/1S8_mW-Zf4YaK4WSDO1mJvs8Fh1mnCjNH?usp=drive_link

Extract the ZIP file before running the project.
