"""Per-sample Docker prediction loop and the persistent ASR server protocol (fakes only; no GPU, no network)."""
import io
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from codes.agent import asr_server
from codes.agent.docker_predict import AsrClient, predict, predict_sample
from codes.agent.runner import Limits
from tests.test_agent_runner import Backend, Env, FINISH

CATALOG = {"apps": [{"tools": [{"name": "sys.ask_missing_info", "parameters": {}}]}]}


class FakeASR:
    def __init__(self, seconds=0.1, fail_on=None):
        self.calls, self.seconds, self.fail_on = [], seconds, fail_on

    def transcribe(self, paths):
        self.calls.append([Path(p).name for p in paths])
        if self.fail_on and any(self.fail_on in str(p) for p in paths):
            raise RuntimeError("asr broke")
        return [f"text {i}" for i, _ in enumerate(paths)], self.seconds


class PredictTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.split = "private_test"
        base = self.data / self.split
        (base / "audio").mkdir(parents=True)
        self.records = []
        for sid in ("p1", "p2", "p3"):
            (base / "audio" / f"{sid}.wav").write_bytes(f"audio {sid}".encode())
            (base / "audio" / f"{sid}_u1.wav").write_bytes(f"audio {sid} u1".encode())
            self.records.append({"id": sid, "audio": f"audio/{sid}.wav", "context": {"installed_apps": {}},
                                 "history": [{"role": "user", "audio": f"audio/{sid}_u1.wav"}]})
        (base / f"{self.split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.records), encoding="utf-8")
        (base / f"{self.split}_tools_catalog.json").write_text(json.dumps(CATALOG), encoding="utf-8")
        self.envs = []

        def environment(split, sid, root):
            self.envs.append((split, sid))
            return Env()
        self.runtime = SimpleNamespace(ToolEnv=environment)
        self.out = self.root / "result" / "submission.jsonl"

    def backend(self, n=10):
        backend = Backend([FINISH] * n)
        backend.is_production = True
        return backend

    def run_predict(self, asr=None, **kw):
        return predict(self.data, self.split, self.out, asr=asr or FakeASR(), backend=self.backend(), runtime=self.runtime,
                       log=lambda *_: None, **kw)

    def rows(self):
        return [json.loads(line) for line in self.out.read_text(encoding="utf-8").splitlines()]

    def test_rows_have_exactly_the_four_fields_and_cover_every_sample_in_order(self):
        summary = self.run_predict()
        rows = self.rows()
        self.assertEqual([r["id"] for r in rows], ["p1", "p2", "p3"])
        for row in rows:
            self.assertEqual(set(row), {"id", "tool_calls", "state_hash", "time"})
            self.assertIsInstance(row["time"], int)
            self.assertGreaterEqual(row["time"], 0)
        self.assertEqual((summary["samples"], summary["errors"]), (3, 0))

    def test_one_tool_environment_per_sample_on_the_graders_split(self):
        self.run_predict()
        self.assertEqual(self.envs, [("private_test", "p1"), ("private_test", "p2"), ("private_test", "p3")])

    def test_asr_gets_the_request_and_the_history_clips_of_each_sample(self):
        asr = FakeASR()
        self.run_predict(asr)
        self.assertEqual(asr.calls[0], ["p1.wav", "p1_u1.wav"])

    def test_a_failing_sample_still_gets_a_row_and_the_rest_continue(self):
        asr = FakeASR(fail_on="p2")
        summary = self.run_predict(asr)
        rows = self.rows()
        self.assertEqual([r["id"] for r in rows], ["p1", "p2", "p3"])
        self.assertEqual(rows[1]["tool_calls"], [])
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(len(asr.calls), 3)

    def test_the_agent_gets_what_remains_of_the_budget_after_asr(self):
        clock_values = iter([0.0, 20.0, 20.0, 21.0, 21.0, 22.0, 22.0, 23.0, 23.0, 24.0, 24.0, 25.0, 25.0, 26.0, 26.0, 27.0,
                             27.0, 28.0, 28.0, 29.0, 29.0, 30.0, 30.0, 31.0, 31.0, 32.0, 32.0, 33.0, 33.0, 34.0])
        seen = []

        def spy(sample_id, request, **kwargs):
            seen.append(kwargs["limits"].seconds)
            raise RuntimeError("stop")
        with patch("codes.agent.docker_predict.run_sample", side_effect=spy):
            row = predict_sample(self.records[0], data_root=self.data, split=self.split, catalog=CATALOG, asr=FakeASR(),
                                 backend=self.backend(), runtime=self.runtime, limits=Limits(seconds=28.0),
                                 guard_mode="enforce", demonstrations=None, clock=lambda: next(clock_values))
        self.assertAlmostEqual(seen[0], 8.0)                    # 28 s minus the 20 s ASR took
        self.assertTrue(row["status"].startswith("error"))

    def test_no_agent_turn_when_asr_used_the_budget(self):
        ticks = iter(range(0, 1000, 40))   # ASR "takes" 40 s
        seen = []

        def spy(sample_id, request, **kwargs):
            seen.append(kwargs["limits"].seconds)
            raise RuntimeError("stop")
        with patch("codes.agent.docker_predict.run_sample", side_effect=spy):
            predict_sample(self.records[0], data_root=self.data, split=self.split, catalog=CATALOG, asr=FakeASR(),
                           backend=self.backend(), runtime=self.runtime, limits=Limits(seconds=28.0),
                           guard_mode="enforce", demonstrations=None, clock=lambda: float(next(ticks)))
        self.assertEqual(seen, [])                                # the agent never ran
        self.assertEqual(self.envs, [("private_test", "p1")])    # one untouched environment for the row
        row = predict_sample(self.records[1], data_root=self.data, split=self.split, catalog=CATALOG, asr=FakeASR(),
                             backend=self.backend(), runtime=self.runtime, limits=Limits(seconds=28.0),
                             guard_mode="enforce", demonstrations=None, clock=lambda: float(next(ticks)))
        self.assertEqual((row["status"], row["tool_calls"]), ("fallback_no_agent_time", []))

    def test_limit_runs_a_prefix_only(self):
        self.run_predict(limit=2)
        self.assertEqual([r["id"] for r in self.rows()], ["p1", "p2"])

    def test_duplicate_ids_are_refused_before_any_work(self):
        path = self.data / self.split / f"{self.split}.jsonl"
        path.write_text(json.dumps(self.records[0]) + "\n" + json.dumps(self.records[0]) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_predict()
        self.assertFalse(self.out.exists())


class AsrServerTests(unittest.TestCase):
    class Recognizer:
        def __init__(self):
            self.batches = []

        def transcribe_many(self, paths, batch_size):
            self.batches.append((list(paths), batch_size))
            if "bad" in paths:
                raise ValueError("cannot read")
            return [p.upper() for p in paths]

    def test_serve_answers_requests_and_stops_on_quit(self):
        rec = self.Recognizer()
        stdin = io.StringIO("\n".join(json.dumps(r) for r in (
            {"op": "transcribe", "paths": ["a", "b"]}, {"op": "transcribe", "paths": ["bad"]},
            {"op": "transcribe", "paths": ["c"]}, {"op": "quit"}, {"op": "transcribe", "paths": ["never"]})) + "\n")
        stdout = io.StringIO()
        served = asr_server.serve(rec, stdin, stdout, batch_size=8)
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(served, 2)
        self.assertEqual(replies[0]["texts"], ["A", "B"])
        self.assertFalse(replies[1]["ok"])
        self.assertIn("cannot read", replies[1]["error"])
        self.assertEqual(replies[2]["texts"], ["C"])
        self.assertEqual(len(replies), 3)
        self.assertEqual(rec.batches[0], (["a", "b"], 2))             # batch = min(clips, 8), like the batch runner

    def test_client_talks_to_a_real_subprocess_speaking_the_protocol(self):
        script = textwrap.dedent("""
            import json, sys
            print(json.dumps({"event": "ready", "load_seconds": 0.5}), flush=True)
            for line in sys.stdin:
                req = json.loads(line)
                if req["op"] == "quit":
                    break
                print(json.dumps({"ok": True, "texts": [p + "!" for p in req["paths"]], "seconds": 0.25}), flush=True)
        """)
        client = AsrClient([sys.executable, "-c", script])
        try:
            self.assertEqual(client.ready["load_seconds"], 0.5)
            self.assertEqual(client.transcribe(["x.wav"]), (["x.wav!"], 0.25))
        finally:
            client.close()
        self.assertIsNotNone(client.process.returncode)

    def test_client_reports_a_server_that_never_gets_ready(self):
        with self.assertRaises(RuntimeError):
            AsrClient([sys.executable, "-c", "pass"])


if __name__ == "__main__":
    unittest.main()
