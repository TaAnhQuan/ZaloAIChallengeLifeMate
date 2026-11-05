import unittest

from codes.evaluation.recognition import recognition_metrics


class RecognitionMetricTests(unittest.TestCase):
    def test_corpus_wer_weights_reference_words_and_preserves_modes(self):
        records = [{"id": "a", "audio_text": "Xin chào, bạn!", "history": [{"audio_text": "Được"}]}]
        rows = [{"id": "a", "asr_seconds": 0.5, "clips": [
            {"kind": "request", "turn_index": None, "text": "xin chào"},
            {"kind": "history", "turn_index": 0, "text": "ĐƯỢC!"}]}]
        result = recognition_metrics(records, rows)
        self.assertEqual(result["recognition"]["request"]["corpus_wer"], 1 / 3)
        self.assertEqual(result["recognition"]["history"]["corpus_wer"], 0)
        self.assertEqual(result["recognition"]["all"]["corpus_wer"], 1 / 4)
        self.assertEqual(result["recognition"]["all"]["normalized_exact_rate"], 0.5)
        self.assertEqual(result["asr_seconds_sum"], 0.5)

    def test_mixed_coverage_rejected(self):
        with self.assertRaises(ValueError):
            recognition_metrics([{"id": "a"}], [{"id": "b"}])


if __name__ == "__main__":
    unittest.main()
