"""Real end-to-end acceptance check; requires installed models and M1/M3 files."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from meetingai.config import AUDIO_PACKAGE_DIR, TEST_CLIPS_CSV, M3_ADAPTER_DIR, OUTPUTS_DIR
from meetingai.alignment import SpeakerTurn
from meetingai.evaluation import evaluate_speaker_diarization
from meetingai.pipeline import MeetingAIPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=M3_ADAPTER_DIR)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        if not (args.checkpoint / name).is_file():
            raise FileNotFoundError(f'Missing {name} in {args.checkpoint}')
    df = pd.read_csv(TEST_CLIPS_CSV)
    rows = df[(df.meeting_id == 'ES2004a') & (df.duration >= 3)]
    audio = []
    for speaker in ('A', 'B'):
        row = rows[rows.speaker == speaker].iloc[0]
        wav, sr = sf.read(AUDIO_PACKAGE_DIR / row.audio_path, dtype='float32')
        assert sr == 16000 and wav.ndim == 1
        audio.append(wav)
    combined = np.concatenate([audio[0], np.zeros(16000, dtype=np.float32), audio[1]])
    ref = [SpeakerTurn('A', 0.0, len(audio[0])/16000),
           SpeakerTurn('B', len(audio[0])/16000 + 1.0, len(combined)/16000)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'ami_two_speakers.wav'
        sf.write(path, combined, 16000)
        pipeline = MeetingAIPipeline(device=args.device)
        output_dir = OUTPUTS_DIR / 'integrated_v2'
        output_dir.mkdir(exist_ok=True, parents=True)
        for mode in ('baseline', 'finetuned'):
            out = pipeline.run(path, num_speakers=2, whisper_mode=mode, finetuned_checkpoint=args.checkpoint, status_cb=print)
            assert not out.empty_speech, mode
            assert out.diarization.effective_num_speakers == 2, mode
            metrics = evaluate_speaker_diarization('AMI_two_speaker_smoke', ref, out.diarization.turns)
            assert metrics.clip_level_accuracy == 1.0, f'{mode}: incorrect speaker mapping {metrics}'
            assert metrics.ref_coverage_agreement >= 0.5, f'{mode}: low reference coverage {metrics}'
            assert len({e.speaker for e in out.aligned_entries if e.speaker != 'Unknown'}) == 2, mode
            assert all(0 <= e.start < e.end <= len(combined)/16000 + .001 for e in out.aligned_entries)
            assert all(a.end <= b.start + 1e-6 for a,b in zip(out.aligned_entries,out.aligned_entries[1:])), mode
            assert ('Fine-tuned' in out.model_label) == (mode == 'finetuned')
            payload = out.to_json_dict()
            payload['smoke_clip_accuracy'] = metrics.clip_level_accuracy
            payload['smoke_ref_coverage_agreement'] = metrics.ref_coverage_agreement
            (output_dir / f'smoke_{mode}.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
            print(f'{mode}: PASS — {out.model_label}\n{out.to_txt()}')


if __name__ == '__main__':
    main()
