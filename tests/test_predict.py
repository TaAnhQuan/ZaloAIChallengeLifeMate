import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from codes.agent.predict import main
from tests.test_agent_runner import Env, FINISH


class PredictTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        base = self.data / "private_test"
        (base / "audio").mkdir(parents=True)
        (base / "audio/a.wav").write_bytes(b"fixture")
        record = {"id": "private_fixture", "audio": "audio/a.wav", "audio_text": "SECRET_REFERENCE",
                  "context": {"installed_apps": {}}, "history": [], "label": {"secret": "SECRET_LABEL"}}
        (base / "private_test.jsonl").write_text(json.dumps(record) + "\n")
        (base / "private_test_tools_catalog.json").write_text(json.dumps({"apps": [{"tools": [
            {"name": "sys.ask_missing_info", "parameters": {}}]}]}))
        self.clients, self.envs = [], []

    def run_cli(self, *, missing_snapshot=False, filtered=False, startup_failure=False, fixed_profile=False):
        clients = self.clients
        class Client:
            def __init__(self, python, arguments, **kwargs):
                self.role = arguments[arguments.index("--role") + 1]
                self.arguments, self.options = arguments, kwargs
                if startup_failure and self.role == "llm":
                    raise RuntimeError("LLM startup failed")
                self.provenance, self.discarded, self.closed = {"role": self.role, "fixture": True}, [], False
                self.messages = []
                clients.append(self)
            def request(self, data, *, deadline):
                self.messages.append(data)
                if self.role == "llm":
                    return {"output": FINISH, "generations": []}
                job = data["job"]
                return {"id": job["id"], "clips": [{**c, "text": "recognized"} for c in job["clips"]],
                        "asr_seconds": .1, "peak_allocated_gib": None}
            def close(self):
                self.closed = True
        def env_factory(*args, **kwargs):
            env = Env(bad_snapshot=missing_snapshot)
            self.envs.append(env)
            return env
        output = self.root / "output"
        arguments = ["--data-root", str(self.data), "--output-dir", str(output), "--asr-python", sys.executable]
        if filtered:
            arguments += ["--limit", "1"]
        if fixed_profile:
            profile = self.root / "profile.json"
            profile.write_text('{"fixture":true}')
            arguments += ["--kernel-profile", str(profile)]
        with patch("codes.agent.predict.ProcessClient", Client), patch("codes.agent.predict.load_runtime",
                return_value=SimpleNamespace(ToolEnv=env_factory)):
            if missing_snapshot or startup_failure:
                with self.assertRaises(RuntimeError):
                    main(arguments)
            else:
                main(arguments)
        return output

    def test_private_split_autodetected_and_time_ms_exported_without_train_data(self):
        output = self.run_cli()
        rows = [json.loads(line) for line in (output / "submission.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {"id", "tool_calls", "state_hash", "time"})
        self.assertIs(type(rows[0]["time"]), int)
        self.assertEqual(len(self.envs), 1)
        self.assertTrue(all(c.closed for c in self.clients))
        self.assertNotIn("SECRET", str([c.messages for c in self.clients]))
        self.assertFalse((self.data / "train").exists())
        predicted = json.loads((output / "predictions.jsonl").read_text())
        self.assertEqual(set(predicted), {"id", "tool_calls", "state_hash"})

    def test_filtered_run_only_exports_preview(self):
        output = self.run_cli(filtered=True)
        self.assertTrue((output / "preview.jsonl").exists())
        self.assertFalse((output / "submission.jsonl").exists())

    def test_profile_is_forwarded_only_to_llm_and_fingerprinted(self):
        output = self.run_cli(fixed_profile=True)
        asr, llm = self.clients
        self.assertNotIn("--kernel-profile", asr.arguments)
        self.assertIn("--kernel-profile", llm.arguments)
        self.assertEqual(llm.options["startup_seconds"], 600)
        manifest = json.loads((output / "manifest.json").read_text())
        import hashlib
        self.assertEqual(manifest["kernel_profile_sha256"],
                         hashlib.sha256(b'{"fixture":true}').hexdigest())

    def test_missing_snapshot_blocks_artifact_and_keeps_checkpoint(self):
        output = self.run_cli(missing_snapshot=True)
        self.assertTrue((output / "checkpoint.jsonl").exists())
        self.assertTrue((output / "failure.json").exists())
        self.assertFalse((output / "submission.jsonl").exists())
        self.assertEqual(len(self.envs), 1)
        self.assertTrue(all(c.closed for c in self.clients))

    def test_startup_failure_closes_asr_before_any_environment_exists(self):
        output = self.run_cli(startup_failure=True)
        self.assertEqual(self.envs, [])
        self.assertTrue(self.clients[0].closed)
        self.assertTrue((output / "failure.json").exists())


if __name__ == "__main__":
    unittest.main()
