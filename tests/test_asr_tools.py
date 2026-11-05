"""History selection, resumability, and quality checks without model dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from codes.asr_tools.audit import audit_rows, review_candidates, risk_cues
from codes.asr_tools.history import collect_history, collect_items, load_completed, main, transcribe_batches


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
        text = self.output.read_text(encoding="utf-8")
        self.output.write_text(text + text, encoding="utf-8")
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
        with patch("codes.asr_tools.history.make_predictor", return_value=predictor):
            self.assertEqual(main(args), 0)
        with patch("codes.asr_tools.history.make_predictor", side_effect=AssertionError("audit must not load a model")):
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

    def make_public_split(self):
        """A public_test-shaped folder: same layout, but no gold text anywhere."""
        (self.data / "public_test" / "audio").mkdir(parents=True)
        record = {
            "id": "public_1", "audio": "audio/final.wav",
            "history": [
                {"role": "user", "audio": "audio/first.wav"},
                {"role": "assistant", "text": "Đã gọi."},
                {"role": "user", "audio": "audio/second.wav"},
            ],
        }
        (self.data / "public_test" / "public_test.jsonl").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        for name in ["first.wav", "second.wav", "final.wav"]:
            (self.data / "public_test" / "audio" / name).write_bytes(b"public audio " + name.encode())

    def test_public_split_has_no_reference_and_uses_its_own_paths(self):
        self.make_public_split()
        items, _ = collect_history(self.data, "public_test")
        self.assertEqual([r["kind"] for r in items], ["u0", "u2"])
        self.assertEqual([r["ref"] for r in items], [None, None])
        self.assertEqual([r["path"] for r in items],
                         ["public_test/audio/first.wav", "public_test/audio/second.wav"])

    def test_train_still_requires_a_reference(self):
        del self.record["history"][0]["audio_text"]
        self.write_record()
        with self.assertRaisesRegex(ValueError, "missing training reference"):
            collect_history(self.data)

    def test_public_cli_transcribes_resumes_and_reports_coverage_only(self):
        self.make_public_split()
        output, report = self.root / "out" / "public_history.jsonl", self.root / "pub_report"
        args = ["--data-root", str(self.data), "--split", "public_test",
                "--output", str(output), "--report-dir", str(report)]
        predictor = Recognizer({"first.wav": "gọi cho Minh", "second.wav": "nhắc tôi tám giờ"})
        with patch("codes.asr_tools.history.make_predictor", return_value=predictor):
            self.assertEqual(main(args), 0)
        with patch("codes.asr_tools.history.make_predictor", side_effect=AssertionError("must not load a model")):
            self.assertEqual(main(args + ["--audit-only"]), 0)
        rows = [json.loads(l) for l in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["id"], r["turn_index"], r["ref"]) for r in rows],
                         [("public_1", 0, None), ("public_1", 2, None)])
        self.assertTrue(all(len(r["audio_sha256"]) == 64 and r["text"] for r in rows))
        summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["split"], summary["n_transcribed"], summary["status"]),
                         ("public_test", 2, "complete"))
        self.assertIsNone(summary["corpus_wer"])
        self.assertFalse((report / "review_queue.csv").exists())

    def test_public_changed_audio_is_detected(self):
        self.make_public_split()
        items, _ = collect_history(self.data, "public_test")
        completed = {}
        transcribe_batches(items, items, completed, data_root=self.data, output=self.output,
                           predictor_factory=lambda: Recognizer({"first.wav": "a", "second.wav": "b"}),
                           batch_size=8)
        (self.data / "public_test/audio/first.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "audio changed"):
            transcribe_batches(items, items, completed, data_root=self.data, output=self.output,
                               predictor_factory=lambda: Recognizer({}), batch_size=8)

    def test_final_kind_picks_one_clip_per_sample(self):
        (self.data / "train" / "audio" / "final.wav").write_bytes(b"final audio")
        items, _ = collect_items(self.data, "train", "final")
        self.assertEqual(len(items), 1)
        self.assertEqual((items[0]["id"], items[0]["kind"], items[0]["turn_index"]), ("train_1", "final", None))
        self.assertEqual(items[0]["path"], "train/audio/final.wav")
        self.assertEqual(items[0]["ref"], "Final request must not be transcribed")

    def test_public_final_kind_has_no_reference(self):
        self.make_public_split()
        items, _ = collect_items(self.data, "public_test", "final")
        self.assertEqual([(r["kind"], r["path"], r["ref"]) for r in items],
                         [("final", "public_test/audio/final.wav", None)])

    def test_final_kind_rejects_unsafe_path_and_missing_train_reference(self):
        self.record["audio"] = "train_environment/train_1/state.json"
        self.write_record()
        with self.assertRaisesRegex(ValueError, "unsafe or unsupported"):
            collect_items(self.data, "train", "final")
        self.record["audio"] = "audio/final.wav"
        del self.record["audio_text"]
        self.write_record()
        with self.assertRaisesRegex(ValueError, "missing training reference"):
            collect_items(self.data, "train", "final")

    def test_unknown_kind_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown audio kind"):
            collect_items(self.data, "train", "everything")

    def test_default_kind_is_still_history(self):
        self.assertEqual(collect_items(self.data)[0], self.items)

    def test_final_cli_uses_its_own_default_files_and_leaves_old_exports_alone(self):
        (self.data / "train" / "audio" / "final.wav").write_bytes(b"final audio")
        old = self.root / "asr_output" / "train_final.jsonl"
        old.parent.mkdir()
        old.write_text('{"id": "train_1", "text": "old", "ref": "x"}\n', encoding="utf-8")
        args = ["--data-root", str(self.data), "--kind", "final"]
        with patch("codes.asr_tools.history.PROJECT_ROOT", self.root),                 patch("codes.asr_tools.history.make_predictor", return_value=Recognizer({"final.wav": "yêu cầu cuối"})):
            self.assertEqual(main(args), 0)
        with patch("codes.asr_tools.history.PROJECT_ROOT", self.root),                 patch("codes.asr_tools.history.make_predictor", side_effect=AssertionError("resume must not load a model")):
            self.assertEqual(main(args), 0)
        new = self.root / "asr_output" / "train_final_verified.jsonl"
        rows = [json.loads(l) for l in new.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["id"], r["kind"], r["turn_index"], r["text"]) for r in rows],
                         [("train_1", "final", None, "yêu cầu cuối")])
        self.assertEqual(len(rows[0]["audio_sha256"]), 64)
        self.assertEqual(json.loads(old.read_text(encoding="utf-8"))["text"], "old")
        summary = json.loads((self.root / "reports" / "final-asr" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["kind"], summary["n_transcribed"], summary["status"]), ("final", 1, "complete"))

    def test_final_clip_changed_audio_is_detected(self):
        (self.data / "train" / "audio" / "final.wav").write_bytes(b"final audio")
        items, _ = collect_items(self.data, "train", "final")
        completed = {}
        transcribe_batches(items, items, completed, data_root=self.data, output=self.output,
                           predictor_factory=lambda: Recognizer({"final.wav": "a"}), batch_size=8)
        (self.data / "train/audio/final.wav").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "audio changed"):
            transcribe_batches(items, items, completed, data_root=self.data, output=self.output,
                               predictor_factory=lambda: Recognizer({}), batch_size=8)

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
