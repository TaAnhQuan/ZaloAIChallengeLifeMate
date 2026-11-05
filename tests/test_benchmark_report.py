import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from codes.agent.audio_inputs import sha
from codes.evaluation.benchmark_report import main, predictions_from_traces, timing_report


class BenchmarkReportTests(unittest.TestCase):
    def trace(self, sid="a", seconds=2):
        call = {"name": "wallet.pay", "arguments": {"amount": 10}}
        return {"submission": {"id": sid, "tool_calls": [call], "state_hash": "f" * 64},
                "production_backend": True, "status": "failed", "termination_reason": "deadline",
                "elapsed_seconds": seconds, "trace": [{"event": "call_started", **call},
                    {"event": "tool_result", "name": call["name"], "result": {"ok": True, "done": False}}]}

    def test_actual_failed_executed_calls_and_deadline_snapshots_are_kept(self):
        trace = self.trace()
        predictions = predictions_from_traces([trace], ["a"])
        self.assertEqual(predictions, [trace["submission"]])
        self.assertEqual(len(predictions[0]["tool_calls"]), 1)

    def test_missing_snapshot_duplicate_id_and_scripted_trace_rejected(self):
        for change in ({"submission": None}, {"production_backend": False}, {"trace": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                predictions_from_traces([{**self.trace(), **change}], ["a"])
        with self.assertRaises(ValueError):
            predictions_from_traces([self.trace(), self.trace()], ["a", "b"])

    def test_call_log_cannot_be_filtered_or_replaced(self):
        trace = self.trace()
        changed = copy.deepcopy(trace)
        changed["submission"]["tool_calls"] = []
        with self.assertRaisesRegex(ValueError, "executed-call"):
            predictions_from_traces([changed], ["a"])

    def test_asr_timing_joins_ids_without_relying_on_order(self):
        traces = [self.trace("a", 29), self.trace("b", 2)]
        result = timing_report(traces, [{"id": "b", "asr_seconds": 3}, {"id": "a", "asr_seconds": 2}])
        self.assertEqual(result["max_seconds"], 31)
        self.assertEqual(result["within_30s"], 1)
        self.assertEqual(result["samples"], [{"id": "a", "seconds": 31}, {"id": "b", "seconds": 5}])
        self.assertEqual(timing_report(traces)["scope"], "agent controller only")
        for audio in ([], [{"id": "a", "asr_seconds": 1}], [{"id": "a", "asr_seconds": 1}] * 2):
            with self.subTest(audio=audio), self.assertRaises(ValueError):
                timing_report(traces, audio)

    def test_complete_report_scores_saved_exports_without_model_or_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (data / "train").mkdir(parents=True)
            trace = self.trace()
            source = data / "train/train.jsonl"
            source.write_text(json.dumps({"id": "a", "label": {"tool_calls": trace["submission"]["tool_calls"],
                "tool_results": [{"ok": True}], "final_state": {}}}) + "\n")
            catalog = data / "train/train_tools_catalog.json"
            catalog.write_text(json.dumps({"apps": [{"tools": [{"name": "wallet.pay", "parameters": {
                "properties": {"amount": {"type": "integer"}}}}]}]}))
            (data / "VERSION").write_text("fixture")
            ids = root / "ids.json"
            selection = {"ids": ["a"], "source_split": "train", "dataset_sha256": sha(source),
                         "catalog_sha256": sha(catalog)}
            ids.write_text(json.dumps(selection))
            run, replay, output = root / "run", root / "replay", root / "output"
            run.mkdir()
            replay.mkdir()
            (run / "traces.jsonl").write_text(json.dumps(trace) + "\n")
            (run / "manifest.json").write_text(json.dumps({**selection, "suite_sha256": sha(ids), "text_mode": "gold"}))
            (replay / "summary.json").write_text(json.dumps({"mode": "gold_replay", "records_sha256": sha(source),
                "kit_version": "fixture"}))
            (replay / "samples.jsonl").write_text(json.dumps({"id": "a", "passed": True,
                "expected_state_hash": "f" * 64, "actual_state_hash": "f" * 64}) + "\n")
            with patch("codes.evaluation.replay.load_runtime", side_effect=AssertionError("no replay")):
                main(["--run-dir", str(run), "--ids-file", str(ids), "--data-root", str(data),
                      "--replay-dir", str(replay), "--output-dir", str(output)])
            summary = json.loads((output / "score/summary.json").read_text())
            self.assertEqual(summary["local_score_100"], 100)
            self.assertEqual(summary["business_failure_results"], 1)
            self.assertEqual(summary["terminations"], {"deadline": 1})
            self.assertEqual(json.loads((output / "predictions.jsonl").read_text()), trace["submission"])


if __name__ == "__main__":
    unittest.main()
