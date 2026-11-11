"""Recognition handoff rejects stale, mixed and incomplete inputs before tools."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from codes.agent.audio_inputs import sha
from codes.agent.prepare_asr import main, write_json
from codes.agent.recognition import ASR_FILES, ROOT, load_recognition, selected_inputs
from codes.agent.asr_worker import ASR_MODEL, ASR_REVISION
from codes.agent.benchmark import main as benchmark_main
from tests.test_agent_audio_inference import Tokenizer
from tests.test_agent_runner import Backend, Env, FINISH


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        base = self.data / "train"
        (base / "audio").mkdir(parents=True)
        (base / "audio/current.wav").write_bytes(b"fixture audio")
        record = {"id": "a", "audio": "audio/current.wav", "audio_text": "SECRET_REFERENCE",
                  "label": {"secret": "SECRET_LABEL"}, "context": {"installed_apps": {}},
                  "history": [{"role": "user", "audio": "audio/current.wav", "audio_text": "SECRET_REFERENCE"}]}
        other = {**record, "id": "b"}
        self.source = base / "train.jsonl"
        self.source.write_text(json.dumps(record) + "\n" + json.dumps(other) + "\n")
        self.catalog = base / "train_tools_catalog.json"
        write_json(self.catalog, {"apps": [{"tools": [{"name": "sys.ask_missing_info", "parameters": {}}]}]})
        self.ids = self.root / "ids.json"
        write_json(self.ids, {"source_split": "train", "ids": ["b", "a"],
                              "dataset_sha256": sha(self.source), "catalog_sha256": sha(self.catalog)})
        self.output = self.root / "recognition"

    def worker(self, command, **kwargs):
        jobs_path = Path(command[command.index("--jobs") + 1])
        jobs = json.loads(jobs_path.read_text())
        self.assertNotIn("SECRET", jobs_path.read_text())
        out = Path(command[command.index("--output-dir") + 1])
        out.mkdir()
        versions = {"torch": "fixture", "transformers": "fixture", "numpy": "fixture", "scipy": "fixture"}
        metadata = {"model_id": ASR_MODEL, "revision": ASR_REVISION, "language": "vi", "device": "cpu",
                    "dtype": "float32", "seed": 0, "do_sample": False, "num_beams": 1, "cache_reuse": False,
                    "batch_size": 8, "jobs_sha256": sha(jobs_path),
                    "batch_policy": "min(sample_clips, configured_batch_size)",
                    **{k: versions[k] for k in ("torch", "transformers", "numpy")},
                    "library_settings": {"model": ASR_MODEL, "revision": ASR_REVISION, "language": "vi",
                        "local_model": False, "device": "cpu", "offline": True, "determinism_seed": 0,
                        "decoding": {"task": "transcribe", "do_sample": False, "num_beams": 1, "language": "vi"},
                        "versions": versions},
                    "asr_source_sha256": {name: sha(ROOT / "codes/zaic_asr" / name) for name in ASR_FILES}}
        write_json(out / "manifest.json", metadata)
        rows = [{"id": j["id"], "clips": [{**c, "text": "recognized text"} for c in j["clips"]],
                 "asr_seconds": 0.1, "peak_allocated_gib": None} for j in jobs]
        (out / "recognized.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def prepare(self, worker=None, extra=()):
        with patch("codes.agent.prepare_asr.subprocess.run", side_effect=worker or self.worker):
            main(["--data-root", str(self.data), "--split", "train", "--ids-file", str(self.ids),
                  "--asr-python", sys.executable, "--asr-device", "cpu", "--output-dir", str(self.output), *extra])

    def custom_worker(self, command, **kwargs):
        """Like `worker`, but records a fine-tuned local ASR folder decoded with beam search."""
        from codes.agent.audio_inputs import model_dir_files
        self.worker(command)
        out = Path(command[command.index("--output-dir") + 1])
        folder, beams = command[command.index("--model-dir") + 1], int(command[command.index("--beams") + 1])
        metadata = json.loads((out / "manifest.json").read_text())
        metadata.update(model_id=folder, revision=None, num_beams=beams,
                        custom_model={"dir": folder, "files_sha256": model_dir_files(folder), "beams": beams})
        metadata["library_settings"].update(model=folder, revision=None, local_model=True)
        metadata["library_settings"]["decoding"]["num_beams"] = beams
        write_json(out / "manifest.json", metadata)

    def make_model_dir(self):
        folder = self.root / "tuned"
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"weights")
        (folder / "config.json").write_text("{}")
        return folder

    def test_custom_asr_model_is_recorded_and_verified(self):
        folder = self.make_model_dir()
        self.prepare(self.custom_worker, extra=("--asr-model-dir", str(folder), "--asr-beams", "5"))
        _, _, provenance = self.load()
        self.assertEqual(provenance["asr"]["custom_model"]["beams"], 5)
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["custom_asr_model"]["beams"], 5)
        (folder / "model.safetensors").write_bytes(b"other weights")      # the folder changed after recognition
        with self.assertRaises(ValueError):
            self.load()

    def test_custom_asr_beams_need_a_model_folder(self):
        with self.assertRaises(SystemExit):
            self.prepare(extra=("--asr-beams", "5"))

    def test_custom_asr_record_cannot_be_forged_or_mismatched(self):
        folder = self.make_model_dir()
        self.prepare(self.custom_worker, extra=("--asr-model-dir", str(folder), "--asr-beams", "5"))
        path = self.output / "asr/manifest.json"
        original = json.loads(path.read_text())
        mutations = {"num_beams": 1, "model_id": "other", "revision": ASR_REVISION,
                     "custom_model": {**original["custom_model"], "beams": 1}}
        for key, value in mutations.items():
            write_json(path, {**original, key: value})
            self.refresh_checksums()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()

    def load(self):
        return load_recognition(self.output, data_root=self.data, split="train", ids_file=self.ids)

    def refresh_checksums(self):
        manifest = json.loads((self.output / "manifest.json").read_text())
        manifest.update(recognized_sha256=sha(self.output / "asr/recognized.jsonl"),
                        worker_manifest_sha256=sha(self.output / "asr/manifest.json"))
        write_json(self.output / "manifest.json", manifest)

    def test_fresh_worker_handoff_preserves_dataset_order_without_references(self):
        self.prepare()
        requests, rows, provenance = self.load()
        self.assertEqual(list(requests), ["a", "b"])
        self.assertEqual(provenance["n_clips"], 4)
        self.assertEqual(len(rows), 2)
        for request in requests.values():
            self.assertNotIn("SECRET", json.dumps(request.to_payload()))
            self.assertEqual(request.request_text, "recognized text")

    def test_corrupt_rows_fail_even_when_checksums_are_updated(self):
        self.prepare()
        path = self.output / "asr/recognized.jsonl"
        original = path.read_text()
        for mutation in ("missing", "duplicate", "index", "empty", "reference", "timing"):
            rows = [json.loads(line) for line in original.splitlines()]
            if mutation == "missing": rows.pop()
            elif mutation == "duplicate": rows[1] = copy.deepcopy(rows[0])
            elif mutation == "index": rows[1]["clips"][1]["turn_index"] = True
            elif mutation == "empty": rows[1]["clips"][0]["text"] = " "
            elif mutation == "reference": rows[1]["clips"][0]["ref"] = "SECRET"
            else: rows[1]["asr_seconds"] = -1
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.refresh_checksums()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.load()

    def test_stale_audio_dataset_catalog_and_selection_rejected(self):
        self.prepare()
        for path in (self.data / "train/audio/current.wav", self.source, self.catalog, self.ids):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.load()
            path.write_bytes(original)

    def test_worker_provenance_cannot_silently_change(self):
        self.prepare()
        path = self.output / "asr/manifest.json"
        original = json.loads(path.read_text())
        mutations = {"revision": "other", "seed": True, "cache_reuse": True, "batch_size": 1,
                     "batch_policy": "global", "transformers": "other", "asr_source_sha256": {}}
        for key, value in mutations.items():
            write_json(path, {**original, key: value})
            self.refresh_checksums()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()

    def test_partial_failed_and_tampered_runs_rejected(self):
        self.prepare()
        path = self.output / "manifest.json"
        original = json.loads(path.read_text())
        for patch_value in ({"status": "preparing"}, {"recognized_sha256": "wrong"}, {"source_sha256": {}}):
            write_json(path, {**original, **patch_value})
            with self.subTest(patch_value=patch_value), self.assertRaises(ValueError):
                self.load()

    def test_worker_failure_preserves_partial_run_without_retry(self):
        def failed(command, **kwargs):
            self.worker(command, **kwargs)
            raise subprocess.CalledProcessError(1, command)
        with self.assertRaises(subprocess.CalledProcessError):
            self.prepare(failed)
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["status"], "failed")
        self.assertTrue((self.output / "asr/recognized.jsonl").exists())
        with self.assertRaisesRegex(ValueError, "not ready"):
            self.load()

    def test_invalid_frozen_ids_rejected_before_worker(self):
        original = json.loads(self.ids.read_text())
        for ids in ([], ["a", "a"], ["missing"]):
            write_json(self.ids, {**original, "ids": ids})
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                selected_inputs(self.data, "train", self.ids)
        self.assertFalse(self.output.exists())

    def test_duplicate_json_keys_rejected(self):
        self.ids.write_text('{"ids":[],"ids":["a"]}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            selected_inputs(self.data, "train", self.ids)

    def test_benchmark_preview_still_checks_every_recognition_id_before_runtime(self):
        self.prepare()
        replay = self.root / "reports/gold-replay"
        replay.mkdir(parents=True)
        write_json(replay / "summary.json", {"records_sha256": sha(self.source)})
        (replay / "samples.jsonl").write_text(''.join(json.dumps({"id": sid, "passed": True,
            "expected_state_hash": "f" * 64}) + "\n" for sid in ("a", "b")))
        path = self.output / "asr/recognized.jsonl"
        # The preview selects b, but a must also exist in the verified artifact.
        rows = path.read_text().splitlines()
        path.write_text(rows[1] + "\n")
        self.refresh_checksums()
        with patch("codes.agent.benchmark.ROOT", self.root), patch("codes.agent.benchmark.load_runtime") as runtime:
            with self.assertRaisesRegex(ValueError, "coverage"):
                benchmark_main(["--backend", "transformers", "--model", "qwen3.5", "--text-mode", "verified_asr", "--recognition-run",
                    str(self.output), "--suite", str(self.ids), "--limit", "1", "--output-dir", str(self.root / "bench")])
            runtime.assert_not_called()

    def test_benchmark_requires_explicit_recognition_mode(self):
        for arguments in (["--text-mode", "verified_asr"], ["--recognition-run", str(self.output)]):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                benchmark_main(arguments)

    def test_verified_benchmark_accepts_frozen_manifest_without_scope(self):
        records = [json.loads(line) for line in self.source.read_text().splitlines()]
        for record in records:
            record["label"] = {"tool_calls": []}
        self.source.write_text(''.join(json.dumps(r) + "\n" for r in records))
        selection = json.loads(self.ids.read_text())
        write_json(self.ids, {**selection, "dataset_sha256": sha(self.source)})
        self.prepare()
        replay = self.root / "reports/gold-replay"
        replay.mkdir(parents=True)
        write_json(replay / "summary.json", {"records_sha256": sha(self.source)})
        (replay / "samples.jsonl").write_text(''.join(json.dumps({"id": sid, "passed": True,
            "expected_state_hash": Env().get_state_hash()}) + "\n" for sid in ("a", "b")))
        backend = Backend([FINISH, FINISH])
        backend.is_production = True
        backend.provenance = {"fixture": True}
        backend.tokenizer, backend.context_limit, backend.generations = Tokenizer(), 16384, []
        backend.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                            max_memory_allocated=lambda: 1))
        output = self.root / "benchmark"
        with patch("codes.agent.benchmark.ROOT", self.root), \
             patch("codes.agent.benchmark.load_runtime", return_value=SimpleNamespace(ToolEnv=lambda *a, **k: Env())), \
             patch("codes.agent.backend.TransformersBackend", return_value=backend), \
             patch("codes.agent.backend_select.runtime_snapshot_status", return_value=(True, [])):
            benchmark_main(["--model", "qwen3.5", "--text-mode", "verified_asr", "--recognition-run",
                str(self.output), "--suite", str(self.ids), "--limit", "1", "--output-dir", str(output)])
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["ids"], ["b"])
        self.assertEqual(manifest["transcripts"]["n_samples"], 2)
        self.assertEqual(manifest["scope"], "frozen train validation; local diagnostics")
        self.assertNotIn("SECRET", json.dumps(backend.messages))


if __name__ == "__main__":
    unittest.main()
