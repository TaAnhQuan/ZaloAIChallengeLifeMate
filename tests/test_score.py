"""Training-only scoring coverage, replay provenance, failure visibility and CLI."""
from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from codes.agent.audio_inputs import sha
from codes.evaluation.matching import METRIC_VERSION, catalog_tools
from codes.evaluation.score import evaluate, main, strict_json


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        (self.data / "train").mkdir(parents=True)
        (self.data / "VERSION").write_text("test-kit")
        self.catalog = {"apps": [{"id": "test", "tools": [{"name": "test.send", "parameters": {
            "properties": {"id": {"type": "string"}, "text": {"type": "string", "x-match": "fuzzy"}}}}]}]}
        (self.data / "train/train_tools_catalog.json").write_text(json.dumps(self.catalog))
        self.call = {"name": "test.send", "arguments": {"id": "x", "text": "a b c d e"}}
        self.records = [{"id": "train_0001", "label": {"tool_calls": [self.call], "tool_results": [{"ok": True}], "final_state": {}}},
                        {"id": "train_0002", "label": {"tool_calls": [], "tool_results": [], "final_state": {}}}]
        self.source = self.data / "train/train.jsonl"
        self.source.write_text("".join(json.dumps(r) + "\n" for r in self.records))
        self.replay = self.root / "replay"
        self.replay.mkdir()
        self.replay_summary = {"mode": "gold_replay", "records_sha256": sha(self.source), "kit_version": "test-kit"}
        (self.replay / "summary.json").write_text(json.dumps(self.replay_summary))
        self.hashes = {r["id"]: str(i + 1) * 64 for i, r in enumerate(self.records)}
        self.replay_rows = [{"id": sid, "passed": True, "expected_state_hash": digest, "actual_state_hash": digest}
                            for sid, digest in self.hashes.items()]
        self.write_replay_rows()
        self.spec = self.root / "spec.json"
        self.spec.write_text(json.dumps({"metric": METRIC_VERSION}))
        self.predictions = [{"id": r["id"], "tool_calls": copy.deepcopy(r["label"]["tool_calls"]),
                             "state_hash": self.hashes[r["id"]]} for r in self.records]
        self.predictions[0]["tool_calls"][0]["arguments"]["text"] = "A B C D E"
        self.pred = self.root / "predictions.jsonl"
        self.write_predictions()

    def write_replay_rows(self):
        (self.replay / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.replay_rows))

    def write_predictions(self):
        self.pred.write_text("".join(json.dumps(r) + "\n" for r in self.predictions))

    def cli(self, *extra, self_check=False):
        args = ["--data-root", str(self.data), "--replay-dir", str(self.replay), "--spec", str(self.spec),
                "--output-dir", str(self.root / "output")]
        args += ["--self-check"] if self_check else ["--predictions", str(self.pred)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(args + list(extra))

    def test_saved_predictions_scored_without_any_environment_or_audio(self):
        with patch("codes.evaluation.replay.load_runtime", side_effect=AssertionError("must not replay")):
            self.cli()
        summary = json.loads((self.root / "output/summary.json").read_text())
        self.assertEqual(summary["local_score_100"], 100)
        self.assertEqual(summary["strict_success_count"], 1)
        self.assertEqual(summary["analytical_empty_call_baseline_score_100"], 50)
        self.assertTrue(summary["local_approximation"])
        self.assertFalse(summary["trace_status_available"])
        self.assertEqual(summary["provenance"]["mode"], "saved_train_predictions")

    def test_gold_identity_check_is_labeled_as_self_check(self):
        self.cli(self_check=True)
        summary = json.loads((self.root / "output/summary.json").read_text())
        self.assertEqual(summary["local_score_100"], 100)
        self.assertEqual(summary["provenance"]["mode"], "gold_identity_self_check_not_agent_accuracy")

    def test_public_split_rejected_before_reading_data(self):
        with self.assertRaises(SystemExit) as exc:
            self.cli("--split", "public_test")
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse((self.root / "output").exists())
        with self.assertRaises(ValueError):
            evaluate([], [], {}, {}, split="public_test")

    def test_replay_dataset_kit_and_pass_status_validated(self):
        self.replay_summary["records_sha256"] = "wrong"
        (self.replay / "summary.json").write_text(json.dumps(self.replay_summary))
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.cli()
        self.replay_summary["records_sha256"] = sha(self.source)
        self.replay_summary["kit_version"] = "other-kit"
        (self.replay / "summary.json").write_text(json.dumps(self.replay_summary))
        with self.assertRaisesRegex(ValueError, "kit"):
            self.cli()
        self.replay_summary["kit_version"] = "test-kit"
        (self.replay / "summary.json").write_text(json.dumps(self.replay_summary))
        self.replay_rows[0]["passed"] = False
        self.write_replay_rows()
        with self.assertRaisesRegex(ValueError, "unverified"):
            self.cli()
        self.assertFalse((self.root / "output").exists())

    def test_missing_and_duplicate_expected_hashes_rejected(self):
        rows = copy.deepcopy(self.replay_rows)
        self.replay_rows.pop(); self.write_replay_rows()
        with self.assertRaisesRegex(ValueError, "cover"):
            self.cli()
        self.replay_rows = rows + [rows[0]]; self.write_replay_rows()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.cli()

    def test_prediction_ids_must_cover_selection_exactly(self):
        self.predictions.pop(); self.write_predictions()
        with self.assertRaisesRegex(ValueError, "cover"):
            self.cli()
        self.predictions.append(copy.deepcopy(self.predictions[0])); self.write_predictions()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.cli()

    def test_ids_manifest_provenance_and_unknown_ids_checked(self):
        p = self.root / "ids.json"
        p.write_text(json.dumps({"dataset_sha256": "wrong", "ids": ["train_0001"]}))
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.cli("--ids-file", str(p))
        p.write_text(json.dumps({"dataset_sha256": sha(self.source), "ids": ["public_0001"]}))
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.cli("--ids-file", str(p))

    def test_strict_input_json_rejects_ambiguous_or_nonfinite_numbers(self):
        for raw in ('{"id":1,"id":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError): strict_json(raw)

    def test_ids_manifest_catalog_provenance_checked(self):
        p = self.root / "ids.json"
        p.write_text(json.dumps({"dataset_sha256": sha(self.source), "catalog_sha256": "wrong", "ids": list(self.hashes)}))
        with self.assertRaisesRegex(ValueError, "catalog provenance"):
            self.cli("--ids-file", str(p))

    def traces(self):
        return [{"submission": p, "status": "failed" if i == 0 else "completed",
                 "termination_reason": "deadline" if i == 0 else "finish", "elapsed_seconds": 28.2 if i == 0 else 1,
                 "production_backend": True, "trace": [
                     {"event": "call_started", **call} for call in p["tool_calls"]]}
                for i, p in enumerate(self.predictions)]

    def test_deadline_does_not_erase_calls_or_falsely_zero_quality_score(self):
        scores, summary = evaluate(self.records, self.predictions, self.hashes, catalog_tools(self.catalog), traces=self.traces())
        self.assertEqual(summary["local_score_100"], 100)
        self.assertEqual(summary["terminations"], {"deadline": 1, "finish": 1})
        self.assertEqual(summary["controller_completed"], 1)
        self.assertEqual(scores[0]["controller_status"], "failed")

    def test_trace_export_and_execution_mismatch_rejected(self):
        traces = self.traces()
        traces[0]["trace"] = []
        with self.assertRaisesRegex(ValueError, "executed-call"):
            evaluate(self.records, self.predictions, self.hashes, catalog_tools(self.catalog), traces=traces)
        traces = copy.deepcopy(self.traces())
        traces[0]["submission"]["state_hash"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "differs"):
            evaluate(self.records, self.predictions, self.hashes, catalog_tools(self.catalog), traces=traces)

    def test_reversed_prediction_order_is_reconciled_by_id(self):
        self.predictions.reverse(); self.write_predictions(); self.cli()
        rows = [json.loads(s) for s in (self.root / "output/samples.jsonl").read_text().splitlines()]
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in self.records])

    def test_reports_cannot_overwrite_inputs_or_previous_run(self):
        self.cli()
        before = (self.root / "output/summary.json").read_bytes()
        with self.assertRaises(SystemExit): self.cli()
        self.assertEqual((self.root / "output/summary.json").read_bytes(), before)


if __name__ == "__main__": unittest.main()
