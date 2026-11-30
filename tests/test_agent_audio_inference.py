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

    def run_cli(self, *, filtered=False, worker_error=False, snapshot_error=False, ollama_url=None, extra=(),
                worker_metadata=None, calls=None):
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
            if calls is not None:
                calls.append(command)
            if worker_error:
                raise subprocess.CalledProcessError(1, command)
            jobs_path = Path(command[command.index("--jobs") + 1])
            jobs = json.loads(jobs_path.read_text())
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            row = self.recognized()
            self.assertEqual(jobs, self.jobs())
            (output / "recognized.jsonl").write_text(json.dumps(row) + "\n")
            metadata = worker_metadata(command, jobs_path) if worker_metadata else {"fixture": True}
            (output / "manifest.json").write_text(json.dumps(metadata))
        output = self.root / "output"
        args = ["--data-root", str(self.data), "--split", "public_test", "--output-dir", str(output),
                "--asr-python", str(Path(__file__)),  # Existence only; subprocess is mocked.
                "--demonstrations", str(ROOT / "configs/examples/demonstrations_example.json"),
                *(["--backend", "transformers"] if ollama_url is None else   # never pick the real Ollama by accident
                  ["--backend", "ollama", "--ollama-url", ollama_url])]
        args += list(extra)
        if filtered:
            args += ["--limit", "1"]
        with patch("codes.agent.infer.subprocess.run", side_effect=worker), \
             patch("codes.agent.backend.TransformersBackend", return_value=backend), \
             patch("codes.agent.backend_select.runtime_snapshot_status", return_value=(True, [])), \
             patch("codes.agent.infer.load_runtime", return_value=SimpleNamespace(ToolEnv=environment)):
            if worker_error:
                with self.assertRaises(subprocess.CalledProcessError): main(args)
            elif snapshot_error:
                with self.assertRaisesRegex(RuntimeError, "snapshot"): main(args)
            else:
                main(args)
        return output, envs, backend

    # ---- fine-tuned ASR folder (--asr-model-dir): verified before and after the ASR stage, fail closed ----
    def make_model_dir(self, name="tuned"):
        import struct
        from codes.agent.asr_model_manifest import MANIFEST_NAME, build_manifest
        folder = self.root / name
        folder.mkdir()
        header = json.dumps({"w": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}}).encode()
        (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 12)
        (folder / "config.json").write_text("{}")
        manifest = build_manifest(folder, base_model="vinai/PhoWhisper-small", base_revision="a" * 40)
        (folder / MANIFEST_NAME).write_text(json.dumps(manifest))
        return folder

    def custom_metadata(self, command, jobs_path, *, beams=None, files=None):
        """Worker manifest the real worker would write for a custom folder (valid for recognition.validate_worker)."""
        from codes.agent.audio_inputs import model_dir_files, sha
        from codes.agent.recognition import ASR_FILES
        folder = command[command.index("--model-dir") + 1]
        beams = int(command[command.index("--beams") + 1]) if beams is None else beams
        versions = {"torch": "fixture", "transformers": "fixture", "numpy": "fixture", "scipy": "fixture"}
        return {"model_id": folder, "revision": None, "language": "vi", "device": "cuda:0", "dtype": "float16",
                "seed": 0, "do_sample": False, "num_beams": beams, "cache_reuse": False, "batch_size": 8,
                "jobs_sha256": sha(jobs_path), "batch_policy": "min(sample_clips, configured_batch_size)",
                **{k: versions[k] for k in ("torch", "transformers", "numpy")},
                "library_settings": {"model": folder, "revision": None, "local_model": True, "language": "vi",
                    "device": "cuda:0", "offline": True, "determinism_seed": 0, "versions": versions,
                    "decoding": {"task": "transcribe", "do_sample": False, "num_beams": beams, "language": "vi"}},
                "asr_source_sha256": {name: sha(ROOT / "codes/zaic_asr" / name) for name in ASR_FILES},
                "custom_model": {"dir": folder, "files_sha256": files or model_dir_files(folder), "beams": beams}}

    def test_custom_asr_model_is_verified_passed_to_the_worker_and_recorded(self):
        folder, calls = self.make_model_dir(), []
        output, envs, _ = self.run_cli(extra=["--asr-model-dir", str(folder), "--asr-beams", "5"],
                                       worker_metadata=self.custom_metadata, calls=calls)
        command = calls[0]
        self.assertEqual(command[command.index("--model-dir") + 1], str(folder.resolve()))
        self.assertEqual(command[command.index("--beams") + 1], "5")
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["asr_custom_model"]["beams"], 5)
        self.assertEqual(summary["asr_custom_model"]["parameter_count"], 6)
        self.assertEqual(len(envs), 1)

    def test_default_asr_path_is_unchanged_without_the_new_flags(self):
        calls = []
        output, _, _ = self.run_cli(calls=calls)
        self.assertNotIn("--model-dir", calls[0])
        self.assertNotIn("--beams", calls[0])
        self.assertNotIn("asr_custom_model", json.loads((output / "summary.json").read_text()))
        self.assertNotIn("asr_custom_model", json.loads((output / "manifest.json").read_text()))

    def test_tampered_missing_or_unlisted_model_files_stop_before_any_asr_work(self):
        folder = self.make_model_dir()
        (folder / "config.json").write_text('{"changed": true}')
        calls = []
        with self.assertRaises(SystemExit):
            self.run_cli(extra=["--asr-model-dir", str(folder)], worker_metadata=self.custom_metadata, calls=calls)
        self.assertEqual(calls, [])
        folder = self.make_model_dir("tuned2")
        (folder / "extra.bin").write_bytes(b"x")
        with self.assertRaises(SystemExit):
            self.run_cli(extra=["--asr-model-dir", str(folder)], worker_metadata=self.custom_metadata, calls=calls)
        folder = self.make_model_dir("tuned3")
        (folder / "model_manifest.json").unlink()
        with self.assertRaises(SystemExit):
            self.run_cli(extra=["--asr-model-dir", str(folder)], worker_metadata=self.custom_metadata, calls=calls)
        self.assertEqual(calls, [])

    def test_beams_or_manifest_without_a_model_folder_are_refused(self):
        for extra in (["--asr-beams", "5"], ["--asr-model-manifest", str(self.root / "m.json")]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.run_cli(extra=extra, calls=[])

    def test_worker_reporting_other_beams_or_files_blocks_environments(self):
        folder = self.make_model_dir()
        with self.assertRaisesRegex(ValueError, "different model folder or beam width"):
            self.run_cli(extra=["--asr-model-dir", str(folder), "--asr-beams", "5"],
                         worker_metadata=lambda c, j: self.custom_metadata(c, j, beams=1))
        import shutil
        shutil.rmtree(self.root / "output", ignore_errors=True)         # run_cli always writes to the same folder
        forged = {"model.safetensors": "0" * 64, "config.json": "0" * 64}
        with self.assertRaises(ValueError):
            self.run_cli(extra=["--asr-model-dir", str(folder)],
                         worker_metadata=lambda c, j: self.custom_metadata(c, j, files=forged))

    def test_full_public_cli_works_without_training_files_and_covers_inputs(self):
        output, envs, backend = self.run_cli()
        self.assertFalse((self.data / "train").exists())
        self.assertEqual(len(envs), 1)
        self.assertTrue((output / "submission.jsonl").is_file())
        self.assertEqual(json.loads((output / "summary.json").read_text())["complete_public_coverage"], True)
        self.assertNotIn("DO_NOT_USE", json.dumps(backend.messages))
        self.assertEqual(json.loads((output / "checkpoint.jsonl").read_text())["result"]["submission"]["tool_calls"], [])

    def test_local_ollama_model_is_used_and_a_full_public_run_only_writes_a_preview(self):
        from tests.test_agent_ollama_backend import FakeOllama, tag_entry
        server = FakeOllama({"qwen3.5:4b": tag_entry("qwen3.5:4b", "4.7B")})
        self.addCleanup(server.close)
        output, envs, backend = self.run_cli(ollama_url=server.url)
        self.assertTrue((output / "preview.jsonl").is_file())
        self.assertFalse((output / "submission.jsonl").exists())
        summary = json.loads((output / "summary.json").read_text())
        self.assertFalse(summary["complete_public_coverage"])
        self.assertFalse(summary["production_backend"])
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["backend"], {"kind": "ollama", "model": "qwen3.5:4b", "production": False,
                                              "dev_submission": False})
        self.assertEqual(backend.messages, [])      # the patched Transformers backend was never used
        self.assertTrue(server.requests)

    def test_dev_submission_flag_writes_a_marked_submission_from_a_small_ollama_model(self):
        from tests.test_agent_ollama_backend import FakeOllama, tag_entry
        server = FakeOllama({"qwen3.5:4b": tag_entry("qwen3.5:4b", "4.2B")})
        self.addCleanup(server.close)
        output, envs, backend = self.run_cli(ollama_url=server.url, extra=["--dev-submission"])
        self.assertTrue((output / "submission.jsonl").is_file())
        self.assertTrue((output / "traces.jsonl").is_file())
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual((summary["artifact"], summary["production_backend"], summary["dev_submission"]),
                         ("submission.jsonl", False, True))
        self.assertTrue(json.loads((output / "manifest.json").read_text())["backend"]["dev_submission"])

    def test_dev_submission_is_refused_for_a_model_at_or_above_the_llm_limit_before_any_asr_work(self):
        from tests.test_agent_ollama_backend import FakeOllama, tag_entry
        server = FakeOllama({"qwen3.5:9b": tag_entry("qwen3.5:9b", "9.7B")})
        self.addCleanup(server.close)
        output = self.root / "output"
        with patch("codes.agent.infer.subprocess.run", side_effect=AssertionError("ASR must not start")):
            with self.assertRaises(SystemExit):
                main(["--data-root", str(self.data), "--split", "public_test", "--output-dir", str(output),
                      "--asr-python", str(Path(__file__)), "--backend", "ollama", "--ollama-url", server.url,
                      "--ollama-model", "qwen3.5:9b", "--dev-submission"])
        self.assertFalse(output.exists())

    def test_incomplete_runtime_model_stops_before_any_asr_work_or_output(self):
        output = self.root / "output"
        with patch("codes.agent.infer.subprocess.run", side_effect=AssertionError("ASR must not start")), \
             patch("codes.agent.backend_select.runtime_snapshot_status", return_value=(False, ["shard-1"])):
            with self.assertRaisesRegex(SystemExit, "shard-1"):
                main(["--data-root", str(self.data), "--split", "public_test", "--output-dir", str(output),
                      "--asr-python", str(Path(__file__)), "--backend", "transformers"])
        self.assertFalse(output.exists())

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
