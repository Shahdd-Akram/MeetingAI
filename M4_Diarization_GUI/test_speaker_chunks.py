"""Fast regression tests: no network, model, GPU or dataset needed."""
import unittest
from meetingai.alignment import SpeakerTurn, TranscriptSegment, speaker_conditioned_chunks, align_transcript_with_speakers


class SpeakerChunkTests(unittest.TestCase):
    def test_split_speaker_change(self):
        chunks = speaker_conditioned_chunks([SpeakerTurn('speech', 0, 20)], [SpeakerTurn('Speaker 1', 0, 8), SpeakerTurn('Speaker 2', 8, 20)])
        self.assertEqual(chunks, [SpeakerTurn('Speaker 1', 0, 8), SpeakerTurn('Speaker 2', 8, 20)])
        aligned = align_transcript_with_speakers([TranscriptSegment(0, 8, 'hello'), TranscriptSegment(8, 20, 'hello')], chunks)
        self.assertEqual([x.speaker for x in aligned], ['Speaker 1', 'Speaker 2'])
        self.assertEqual([x.text for x in aligned], ['hello', 'hello'])

    def test_max_length_and_uncovered(self):
        chunks = speaker_conditioned_chunks([SpeakerTurn('speech', 0, 68)], [SpeakerTurn('Speaker 1', 2, 65)])
        self.assertEqual(chunks[0], SpeakerTurn('Unknown', 0, 2))
        self.assertEqual(chunks[-1], SpeakerTurn('Unknown', 65, 68))
        self.assertTrue(all(c.duration <= 30 for c in chunks))
        self.assertAlmostEqual(sum(c.duration for c in chunks), 68)

    def test_no_turns_no_false_speaker(self):
        chunks = speaker_conditioned_chunks([SpeakerTurn('speech', 0, 3)], [])
        self.assertEqual(chunks, [SpeakerTurn('Unknown', 0, 3)])
        self.assertEqual(align_transcript_with_speakers([TranscriptSegment(0, 3, 'hello')], [])[0].speaker, 'Unknown')

    def test_disjoint_speech(self):
        chunks = speaker_conditioned_chunks([SpeakerTurn('speech', 0, 2), SpeakerTurn('speech', 4, 6)], [SpeakerTurn('S1', 0, 6)])
        self.assertEqual(chunks, [SpeakerTurn('S1', 0, 2), SpeakerTurn('S1', 4, 6)])

    def test_reject_overlapping_turns(self):
        with self.assertRaises(ValueError):
            speaker_conditioned_chunks([SpeakerTurn('speech', 0, 7)], [SpeakerTurn('S1', 0, 5), SpeakerTurn('S2', 3, 7)])


if __name__ == '__main__':
    unittest.main()
