"""History selection, resumability, and quality checks without model dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from codes.zaic_asr.audit import audit_rows, review_candidates, risk_cues
from codes.zaic_asr.history import collect_history, load_completed, main, transcribe_batches


class Recognizer:
    def __init__(self, texts):
        self.texts = texts
        self.paths = []

    def transcribe_many(self, paths, batch_size):
        self.paths.extend(paths)
        return [self.texts[path.name] for path in paths]


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        (self.data / "train" / "audio").mkdir(parents=True)
        self.record = {
            "id": "train_1", "audio": "audio/final.wav", "audio_text": "Final request must not be transcribed",
            "history": [
                {"role": "user", "audio": "audio/first.wav", "audio_text": "Gọi cho Minh nhé."},
                {"role": "assistant", "text": "Đã gọi."},
                {"role": "user", "audio": "audio/second.wav", "audio_text": "Nhắc tôi 8 giờ tối mai."},
            ],
        }
        self.write_record()
        for name in ["first.wav", "second.wav"]:
            (self.data / "train" / "audio" / name).write_bytes(b"test audio " + name.encode())
        self.output = self.root / "output" / "history.jsonl"
        self.items, _ = collect_history(self.data)

    def tearDown(self):
        self.temporary.cleanup()

    def write_record(self):
        (self.data / "train" / "train.jsonl").write_text(json.dumps(self.record, ensure_ascii=False) + "\n", encoding="utf-8")

    def run_batches(self, recognizer, completed, selected=None):
        transcribe_batches(self.items, self.items if selected is None else selected, completed,
                           data_root=self.data, output=self.output,
                           predictor_factory=lambda: recognizer, batch_size=1)

    def test_only_user_history_and_actual_history_indexes_are_selected(self):
        self.assertEqual([r["kind"] for r in self.items], ["u0", "u2"])
        self.assertEqual([r["turn_index"] for r in self.items], [0, 2])
        self.assertEqual([r["path"] for r in self.items], ["train/audio/first.wav", "train/audio/second.wav"])

    def test_environment_path_is_rejected_without_reading_it(self):
        self.record["history"][0]["audio"] = "train_environment/train_1/state.json"
        self.write_record()
        with self.assertRaisesRegex(ValueError, "unsafe or unsupported"):
            collect_history(self.data)

    def test_transcription_receives_only_paths_and_resume_skips_finished_audio(self):
        completed = {}
        predictor = Recognizer({"first.wav": "gọi cho Minh", "second.wav": "nhắc tôi tám giờ"})
        self.run_batches(predictor, completed)
        self.assertEqual(len(predictor.paths), 2)
        self.assertTrue(all(isinstance(path, Path) for path in predictor.paths))
        resumed = load_completed(self.output, self.items)
        self.assertEqual(completed, resumed)

        def forbidden_factory():
            raise AssertionError("completed work must not load the model")

        transcribe_batches(self.items, self.items, resumed, data_root=self.data, output=self.output,
                           predictor_factory=forbidden_factory, batch_size=8)

    def test_completed_batch_survives_later_failure(self):
        completed = {}
        predictor = Recognizer({"first.wav": "gọi Minh"})
        with self.assertRaises(KeyError):
            self.run_batches(predictor, completed)
        saved = load_completed(self.output, self.items)
        self.assertEqual(list(saved), [("train_1", "u0")])
        self.run_batches(Recognizer({"second.wav": "nhắc tám giờ"}), saved)
        self.assertEqual(len(load_completed(self.output, self.items)), 2)

    def test_changed_audio_cannot_silently_reuse_a_transcript(self):
        completed = {}
        self.run_batches(Recognizer({"first.wav": "a", "second.wav": "b"}), completed)
        (self.data / "train/audio/first.wav").write_bytes(b"changed audio")
        with self.assertRaisesRegex(ValueError, "audio changed"):
            self.run_batches(Recognizer({}), completed)

    def test_malformed_batch_is_not_checkpointed(self):
        class Broken:
            def transcribe_many(self, paths, batch_size):
                return []

        with self.assertRaisesRegex(ValueError, "incomplete batch"):
            self.run_batches(Broken(), {})
        self.assertFalse(self.output.exists())

    def test_duplicate_checkpoint_keys_are_rejected(self):
        completed = {}
        self.run_batches(Recognizer({"first.wav": "a", "second.wav": "b"}), completed)
        text = self.output.read_text()
        self.output.write_text(text + text)
        with self.assertRaisesRegex(ValueError, "duplicate or unknown"):
            load_completed(self.output, self.items)

    def test_dry_run_uses_no_model_and_produces_no_fake_transcripts(self):
        report = self.root / "report"
        code = main(["--data-root", str(self.data), "--output", str(self.output),
                     "--report-dir", str(report), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertFalse(self.output.exists())
        summary = json.loads((report / "summary.json").read_text())
        self.assertEqual(summary["n_history_total"], 2)
        self.assertEqual(summary["n_transcribed"], 0)
        self.assertIsNone(summary["corpus_wer"])

    def test_missing_audio_is_reported_as_incomplete(self):
        (self.data / "train/audio/second.wav").unlink()
        report = self.root / "report"
        code = main(["--data-root", str(self.data), "--output", str(self.output),
                     "--report-dir", str(report), "--dry-run"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads((report / "summary.json").read_text())["n_missing_audio"], 1)

    def test_cli_checkpoint_can_be_audited_and_rejects_a_changed_config(self):
        report = self.root / "report"
        args = ["--data-root", str(self.data), "--output", str(self.output), "--report-dir", str(report)]
        predictor = Recognizer({"first.wav": "gọi cho Minh nhé", "second.wav": "nhắc tôi tám giờ tối mai"})
        with patch("codes.zaic_asr.history.make_predictor", return_value=predictor):
            self.assertEqual(main(args), 0)
        with patch("codes.zaic_asr.history.make_predictor", side_effect=AssertionError("audit must not load a model")):
            self.assertEqual(main(args + ["--audit-only"]), 0)
            self.assertEqual(main(args + ["--batch-size", "2"]), 2)
        summary = json.loads((report / "summary.json").read_text())
        self.assertEqual(summary["n_transcribed"], 2)
        self.assertEqual(summary["n_scored"], 2)

    def test_empty_transcript_is_retried(self):
        completed = {}
        self.run_batches(Recognizer({"first.wav": "", "second.wav": "b"}), completed)
        retry = Recognizer({"first.wav": "a"})
        self.run_batches(retry, completed)
        self.assertEqual([p.name for p in retry.paths], ["first.wav"])
        self.assertEqual(completed[("train_1", "u0")]["text"], "a")

    def test_audit_weights_words_rather_than_averaging_sample_wer(self):
        rows = [{"id": "a", "kind": "u0", "ref": "a b c d", "text": "a b c d"},
                {"id": "b", "kind": "u0", "ref": "e", "text": "x"}]
        metrics, scored = audit_rows(rows)
        self.assertAlmostEqual(metrics["corpus_wer"], 0.2)
        self.assertAlmostEqual(metrics["mean_sample_wer"], 0.5)
        self.assertEqual(scored[1]["wer"], 1)

    def test_name_amount_time_and_negation_are_review_candidates(self):
        cues = risk_cues("Nhắc Minh chuyển 50 nghìn lúc 8 giờ, à không, đừng chuyển nhé.")
        self.assertEqual(set(cues), {"names", "amounts", "times", "negation", "corrections"})
        self.assertIn("minh", cues["names"])
        self.assertNotIn("nhắc", cues["names"])

    def test_sentence_initial_capitalization_is_not_a_name_by_itself(self):
        self.assertNotIn("names", risk_cues("Xóa cái sớm nhất giúp tôi nhé."))
        self.assertIn("htv7", risk_cues("Mở tivi kênh HTV7 đi.")["names"])

    def test_clock_and_coworker_are_not_currency_amounts(self):
        self.assertNotIn("amounts", risk_cues("Tìm Lan đồng nghiệp với."))
        self.assertNotIn("amounts", risk_cues("Đặt đồng hồ báo thức."))
        self.assertIn("amounts", risk_cues("Chuyển năm mươi đồng."))

    def test_unobserved_risk_group_has_no_measured_wer(self):
        metrics, _ = audit_rows([{"id": "a", "kind": "u0", "ref": "bật đèn", "text": "bật đèn"}])
        self.assertEqual(metrics["risk_groups"]["corrections"]["clips"], 0)
        self.assertIsNone(metrics["risk_groups"]["corrections"]["corpus_wer"])

    def test_review_queue_is_bounded_and_has_no_duplicate_clips(self):
        _, scored = audit_rows([{"id": str(i), "kind": "u0", "ref": "Gọi Minh lúc 8 giờ", "text": ""} for i in range(10)])
        selected = review_candidates(scored, 3)
        self.assertEqual(len(selected), 3)
        self.assertEqual(len({(r["id"], r["kind"]) for r in selected}), 3)


if __name__ == "__main__":
    unittest.main()
