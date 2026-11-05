"""Audio provenance, no-reference handoff and complete/preview CLI contracts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from codes.agent.audio_inputs import make_audio_jobs, recognized_request, resolve_audio
from codes.agent.asr_worker import ASR_MODEL, ASR_REVISION, create_recognizer, recognize_jobs
from codes.agent.infer import main, select_records
from tests.test_agent_runner import Backend, Env, FINISH


ROOT = Path(__file__).resolve().parents[1]
CATALOG = {"apps": [{"tools": [{"name": "sys.ask_missing_info", "parameters": {}}]}]}


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "prompt"

    def __call__(self, prompt, **kwargs):
        return {"input_ids": [1, 2, 3]}


class AudioInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.record = {"id": "public_fixture", "audio": "audio/current.wav",
            "audio_text": "DO_NOT_USE_REFERENCE", "label": {"secret": "DO_NOT_USE_LABEL"},
            "context": {"installed_apps": {}}, "history": [
                {"role": "user", "audio": "audio/u1.wav", "audio_text": "DO_NOT_USE_REFERENCE"},
                {"role": "assistant", "text": "Previous response", "tool_calls": []},
                {"role": "user", "audio": "audio/u2.wav", "audio_text": "DO_NOT_USE_REFERENCE"}]}
        for name in ("current.wav", "u1.wav", "u2.wav"):
            p = self.data / "public_test/audio" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"audio fixture")

    def jobs(self):
        return make_audio_jobs([self.record], data_root=self.data, split="public_test")

    def recognized(self):
        job = self.jobs()[0]
        return {"id": job["id"], "clips": [{**c, "text": f"recognized {i}"} for i, c in enumerate(job["clips"])],
                "asr_seconds": 0.1, "peak_allocated_gib": 0.5}

    def test_original_history_indices_and_no_reference_handoff(self):
        job = self.jobs()[0]
        self.assertEqual([c["turn_index"] for c in job["clips"]], [None, 0, 2])
        self.assertNotIn("DO_NOT_USE", json.dumps(job))
        request = recognized_request(self.record, job, self.recognized(), catalog=CATALOG)
        self.assertEqual(request.request_text, "recognized 0")
        self.assertEqual(request.history[2]["text"], "recognized 2")
        self.assertNotIn("DO_NOT_USE", json.dumps(request.to_payload()))

    def test_empty_missing_and_misindexed_recognition_rejected(self):
        for mutation in ("empty", "missing", "wrong_index", "wrong_hash", "extra_ref", "wrong_id"):
            row = self.recognized()
            if mutation == "empty": row["clips"][0]["text"] = " "
            elif mutation == "missing": row["clips"].pop()
            elif mutation == "wrong_index": row["clips"][1]["turn_index"] = 1
            elif mutation == "wrong_hash": row["clips"][0]["audio_sha256"] = "wrong"
            elif mutation == "extra_ref": row["clips"][0]["ref"] = "secret"
            else: row["id"] = "another_sample"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                recognized_request(self.record, self.jobs()[0], row, catalog=CATALOG)

    def test_audio_paths_cannot_read_environment_or_escape(self):
        for relative in ("../outside.wav", "/tmp/file.wav", "public_test_environment/state.wav", "audio/../state.wav", "audio\\file.wav"):
            with self.subTest(path=relative), self.assertRaises(ValueError):
                resolve_audio(self.data, "public_test", relative)
        outside = self.root / "outside.wav"
        outside.write_bytes(b"outside")
        (self.data / "public_test/audio/link.wav").symlink_to(outside)
        with self.assertRaises(ValueError):
            resolve_audio(self.data, "public_test", "audio/link.wav")

    def test_duplicate_sample_ids_rejected(self):
        with self.assertRaises(ValueError):
            make_audio_jobs([self.record, self.record], data_root=self.data, split="public_test")

    def test_worker_uses_all_wavs_and_returns_measured_recognition(self):
        calls = []
        recognizer = SimpleNamespace(transcribe_many=lambda paths, batch_size: (
            calls.append((paths, batch_size)) or ["fresh text"] * len(paths)))
        clock = iter([1.0, 1.25])
        rows = list(recognize_jobs(self.jobs(), recognizer=recognizer, data_root=self.data,
                                  split="public_test", batch_size=2, clock=lambda: next(clock)))
        self.assertEqual(len(calls[0][0]), 3)
        self.assertEqual(calls[0][1], 2)
        self.assertEqual(rows[0]["asr_seconds"], 0.25)
        self.assertEqual(rows[0]["clips"][0]["text"], "fresh text")

    def test_worker_uses_public_library_and_disables_cache_for_timing(self):
        calls = []
        class FakeASR:
            def __init__(self, model, **kwargs):
                calls.append(("construct", model, kwargs))
            def warmup(self):
                calls.append(("warmup",))
        library = SimpleNamespace(ASR=FakeASR, configure_determinism=lambda seed: calls.append(("seed", seed)))
        with patch.dict(sys.modules, {"codes.zaic_asr": library}):
            self.assertIsInstance(create_recognizer("cuda:0"), FakeASR)
        self.assertEqual(calls, [("seed", 0), ("construct", ASR_MODEL, {
            "device": "cuda:0", "language": "vi", "revision": ASR_REVISION,
            "offline": True, "memory_cache": False}), ("warmup",)])

    def test_worker_caps_batch_to_sample_clip_count(self):
        batches = []
        recognizer = SimpleNamespace(transcribe_many=lambda paths, batch_size: (
            batches.append(batch_size) or ["recognized"] * len(paths)))
        list(recognize_jobs(self.jobs(), recognizer=recognizer, data_root=self.data,
                            split="public_test", batch_size=8))
        self.assertEqual(batches, [3])

    def test_worker_rejects_audio_changed_after_manifest(self):
        jobs = self.jobs()
        (self.data / "public_test/audio/current.wav").write_bytes(b"changed")
        recognizer = SimpleNamespace(transcribe_many=lambda *a, **k: self.fail("ASR should not run"))
        with self.assertRaisesRegex(ValueError, "changed"):
            list(recognize_jobs(jobs, recognizer=recognizer, data_root=self.data,
                                split="public_test", batch_size=1))

    def test_worker_never_falls_back_for_empty_or_short_outputs(self):
        for texts in (["", "text", "text"], ["text"]):
            recognizer = SimpleNamespace(transcribe_many=lambda *a, **k: texts)
            with self.assertRaises(ValueError):
                list(recognize_jobs(self.jobs(), recognizer=recognizer, data_root=self.data,
                                    split="public_test", batch_size=1))

    def test_selection_preserves_dataset_order_and_validates_ids(self):
        rows = [{"id": "a"}, {"id": "b"}]
        self.assertEqual(select_records(rows, ids=["b", "a"]), rows)
        self.assertEqual(select_records(rows, limit=1), rows[:1])
        for kwargs in ({"ids": ["missing"]}, {"ids": ["a", "a"]}, {"limit": 0}, {"limit": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_records(rows, **kwargs)

    def run_cli(self, *, filtered=False, worker_error=False, snapshot_error=False):
        source = self.data / "public_test/public_test.jsonl"
        source.write_text(json.dumps(self.record) + "\n")
        (source.parent / "public_test_tools_catalog.json").write_text(json.dumps(CATALOG))
        backend = Backend([FINISH, FINISH])
        backend.is_production = True  # Simulates the backend constructor in this isolated CLI test.
        backend.provenance = {"fixture": True}
        backend.tokenizer = Tokenizer()
        backend.context_limit = 16384
        backend.generations = []
        backend.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                            max_memory_allocated=lambda: 1))
        envs = []
        def environment(split, sid, root):
            envs.append((split, sid, root))
            return Env(bad_snapshot=snapshot_error)
        def worker(command, **kwargs):
            if worker_error:
                raise subprocess.CalledProcessError(1, command)
            jobs = json.loads(Path(command[command.index("--jobs") + 1]).read_text())
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            row = self.recognized()
            self.assertEqual(jobs, self.jobs())
            (output / "recognized.jsonl").write_text(json.dumps(row) + "\n")
            (output / "manifest.json").write_text(json.dumps({"fixture": True}))
        output = self.root / "output"
        args = ["--data-root", str(self.data), "--split", "public_test", "--output-dir", str(output),
                "--asr-python", str(Path(__file__)),  # Existence only; subprocess is mocked.
                "--demonstrations", str(ROOT / "configs/agent_demonstrations_v1.json")]
        if filtered:
            args += ["--limit", "1"]
        with patch("codes.agent.infer.subprocess.run", side_effect=worker), \
             patch("codes.agent.backend.TransformersBackend", return_value=backend), \
             patch("codes.agent.infer.load_runtime", return_value=SimpleNamespace(ToolEnv=environment)):
            if worker_error:
                with self.assertRaises(subprocess.CalledProcessError): main(args)
            elif snapshot_error:
                with self.assertRaisesRegex(RuntimeError, "snapshot"): main(args)
            else:
                main(args)
        return output, envs, backend

    def test_full_public_cli_works_without_training_files_and_covers_inputs(self):
        output, envs, backend = self.run_cli()
        self.assertFalse((self.data / "train").exists())
        self.assertEqual(len(envs), 1)
        self.assertTrue((output / "submission.jsonl").is_file())
        self.assertEqual(json.loads((output / "summary.json").read_text())["complete_public_coverage"], True)
        self.assertNotIn("DO_NOT_USE", json.dumps(backend.messages))
        self.assertEqual(json.loads((output / "checkpoint.jsonl").read_text())["result"]["submission"]["tool_calls"], [])

    def test_filtered_public_run_can_only_export_preview(self):
        output, envs, _ = self.run_cli(filtered=True)
        self.assertTrue((output / "preview.jsonl").is_file())
        self.assertFalse((output / "submission.jsonl").exists())
        self.assertEqual(len(envs), 1)

    def test_asr_failure_blocks_environments_and_exports(self):
        output, envs, _ = self.run_cli(worker_error=True)
        self.assertEqual(envs, [])
        self.assertTrue((output / "failure.json").is_file())
        self.assertFalse((output / "submission.jsonl").exists())

    def test_missing_snapshot_is_checkpointed_without_retry_or_export(self):
        output, envs, _ = self.run_cli(snapshot_error=True)
        self.assertEqual(len(envs), 1)
        checkpoint = json.loads((output / "checkpoint.jsonl").read_text())
        self.assertIsNone(checkpoint["result"]["submission"])
        self.assertEqual(checkpoint["result"]["termination_reason"], "snapshot_error")
        self.assertFalse((output / "submission.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
