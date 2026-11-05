import json
import os
import re
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from codes.zaic_asr import model, runtime
from codes.zaic_asr.config import MODEL_ID, REVISION
from codes.zaic_asr.fingerprint import audio_fingerprint


class FakePipe:
    """Stands in for the transformers pipeline. The "audio" is the file text; the transcript is `heard:<audio>`."""

    def __init__(self, delay=0.0):
        self.calls = []
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, audio, batch_size, generate_kwargs):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        self.calls.append([a["raw"] for a in audio])
        with self._lock:
            self.active -= 1
        return [{"text": f" heard:{a['raw']} "} for a in audio]


def fake_load_audio(path):
    return Path(path).read_text(encoding="utf-8")


class ModelTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        patcher = mock.patch.object(model, "load_audio", fake_load_audio)
        patcher.start()
        self.addCleanup(patcher.stop)

    def clip(self, name, content):
        path = self.dir / name
        path.write_text(content, encoding="utf-8")
        return path

    def asr(self, pipe=None, **kwargs):
        recognizer = model.ASR(**kwargs)
        recognizer._pipe = pipe or FakePipe()
        return recognizer


class CacheTests(ModelTestCase):
    def test_fingerprint_depends_on_content_only(self):
        a = self.clip("a.wav", "same")
        b = self.clip("b.wav", "same")
        c = self.clip("c.wav", "diff")
        self.assertEqual(audio_fingerprint(a), audio_fingerprint(b))
        self.assertNotEqual(audio_fingerprint(a), audio_fingerprint(c))

    def test_same_bytes_at_another_path_hit_the_cache(self):
        pipe = FakePipe()
        asr = self.asr(pipe)
        self.assertEqual(asr.transcribe(self.clip("a.wav", "hello")), "heard:hello")
        self.assertEqual(asr.transcribe(self.clip("moved.wav", "hello")), "heard:hello")
        self.assertEqual(len(pipe.calls), 1)

    def test_different_bytes_with_same_size_and_mtime_miss(self):
        pipe = FakePipe()
        asr = self.asr(pipe)
        first = self.clip("a.wav", "aaaa")
        asr.transcribe(first)
        stamp = first.stat().st_mtime_ns
        second = self.clip("b.wav", "bbbb")
        os.utime(second, ns=(stamp, stamp))
        self.assertEqual(asr.transcribe(second), "heard:bbbb")
        self.assertEqual(len(pipe.calls), 2)

    def test_replaced_file_at_same_path_misses(self):
        pipe = FakePipe()
        asr = self.asr(pipe)
        path = self.clip("a.wav", "one1")
        asr.transcribe(path)
        stamp = path.stat().st_mtime_ns
        path.write_text("two2", encoding="utf-8")
        os.utime(path, ns=(stamp, stamp))
        self.assertEqual(asr.transcribe(path), "heard:two2")

    def test_empty_cache_runs_the_model_and_file_cache_survives_a_restart(self):
        cache = self.dir / "cache" / "asr.jsonl"
        clip = self.clip("a.wav", "hello")
        first_pipe = FakePipe()
        self.assertEqual(self.asr(first_pipe, cache=cache).transcribe(clip), "heard:hello")
        self.assertEqual(len(first_pipe.calls), 1)
        second_pipe = FakePipe()
        self.assertEqual(self.asr(second_pipe, cache=cache).transcribe(self.clip("b.wav", "hello")), "heard:hello")
        self.assertEqual(second_pipe.calls, [])

    def test_old_format_cache_lines_are_read_but_never_reused(self):
        cache = self.dir / "old.jsonl"
        clip = self.clip("a.wav", "hello")
        st = clip.stat()
        old_key = f"{model.MODEL_ID}|None|vi|greedy-v1|{clip.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        cache.write_text(json.dumps({"key": old_key, "text": "stale"}) + "\n", encoding="utf-8")
        pipe = FakePipe()
        self.assertEqual(self.asr(pipe, cache=cache).transcribe(clip), "heard:hello")
        self.assertEqual(len(pipe.calls), 1)

    def test_memory_cache_can_be_turned_off(self):
        pipe = FakePipe()
        asr = self.asr(pipe, memory_cache=False)
        clip = self.clip("a.wav", "hello")
        asr.transcribe(clip)
        asr.transcribe(clip)
        self.assertEqual(len(pipe.calls), 2)

    def test_clear_cache_forces_a_new_run(self):
        pipe = FakePipe()
        asr = self.asr(pipe)
        clip = self.clip("a.wav", "hello")
        asr.transcribe(clip)
        asr.clear_cache()
        asr.transcribe(clip)
        self.assertEqual(len(pipe.calls), 2)

    def test_settings_are_part_of_the_key(self):
        clip = self.clip("a.wav", "hello")
        self.assertNotEqual(self.asr(language="vi")._key(clip), self.asr(language="en")._key(clip))
        self.assertNotEqual(self.asr(revision="a")._key(clip), self.asr(revision="b")._key(clip))

    def test_results_keep_input_order_and_missing_file_raises(self):
        asr = self.asr()
        clips = [self.clip(f"{n}.wav", n) for n in "xyz"]
        self.assertEqual(asr.transcribe_many(clips, batch_size=2), ["heard:x", "heard:y", "heard:z"])
        with self.assertRaises(FileNotFoundError):
            asr.transcribe_many([self.dir / "missing.wav"])


class ConfigTests(ModelTestCase):
    def test_hub_id_defaults_to_the_pinned_revision_and_none_means_unpinned(self):
        self.assertEqual(model.ASR().revision, REVISION)
        self.assertIsNone(model.ASR(revision=None).revision)

    def test_local_folder_ignores_revision_and_is_reported(self):
        asr = model.ASR(str(self.dir), revision="abc")
        self.assertTrue(asr.local_model)
        self.assertIsNone(asr.revision)
        self.assertTrue(asr.settings()["local_model"])

    def test_settings_are_json_serializable_and_complete(self):
        s = model.ASR(language="vi").settings()
        json.dumps(s)
        self.assertEqual(s["model"], MODEL_ID)
        self.assertEqual(s["revision"], REVISION)
        self.assertEqual(s["language"], "vi")
        self.assertEqual(s["decoding"]["num_beams"], 1)
        self.assertFalse(s["decoding"]["do_sample"])
        self.assertIn("torch", s["versions"])

    def test_offline_sets_the_hub_variable_when_the_model_loads(self):
        seen = {}

        def pipeline(*args, **kwargs):
            seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
            return FakePipe()

        fake_torch = types.SimpleNamespace(
            float16="f16", float32="f32", cuda=types.SimpleNamespace(is_available=lambda: False))
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.dict(
                sys.modules, {"torch": fake_torch, "transformers": types.SimpleNamespace(pipeline=pipeline)}):
            os.environ.pop("HF_HUB_OFFLINE", None)
            model.ASR(device="cpu", offline=True)._load()
            self.assertEqual(seen["offline"], "1")
            os.environ.pop("HF_HUB_OFFLINE", None)
            model.ASR(device="cpu")._load()
            self.assertIsNone(seen["offline"])

    def test_warmup_loads_the_model_once_and_returns_self(self):
        created = []
        fake_torch = types.SimpleNamespace(
            float16="f16", float32="f32", cuda=types.SimpleNamespace(is_available=lambda: False))

        def pipeline(*args, **kwargs):
            created.append(1)
            return FakePipe()

        asr = model.ASR(device="cpu")
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": types.SimpleNamespace(pipeline=pipeline)}):
            self.assertIs(asr.warmup(), asr)
            asr.warmup()
            asr.transcribe(self.clip("a.wav", "x"))
        self.assertEqual(len(created), 1)

    def test_library_package_contains_only_library_modules(self):
        import codes.zaic_asr as pkg
        self.assertEqual(set(pkg.__all__), {"ASR", "transcribe", "load_audio", "audio_fingerprint",
                                            "configure_determinism", "MODEL_ID", "REVISION"})
        for name in ("wer", "normalize", "evaluate", "audio_items", "transcribe_records"):
            self.assertFalse(hasattr(pkg, name), name)
        modules = {p.stem for p in Path(pkg.__file__).parent.glob("*.py")}
        self.assertEqual(modules, {"__init__", "__main__", "audio", "config", "fingerprint", "model", "runtime"})

    def test_library_never_imports_the_dev_tools(self):
        for path in Path(model.__file__).parent.glob("*.py"):
            imports = re.findall(r"^\s*(?:from|import)\s+\S*asr_tools", path.read_text(encoding="utf-8"), re.M)
            self.assertEqual(imports, [], path.name)

    def test_library_does_not_read_the_mirror_variable(self):
        source = (Path(model.__file__)).read_text(encoding="utf-8")
        self.assertNotIn("ZAIC_HF_ENDPOINT", source)
        self.assertNotIn("HF_ENDPOINT", source)


class DeterminismTests(unittest.TestCase):
    def test_configure_determinism_seeds_and_switches_kernels(self):
        calls = {}
        backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=True, deterministic=False))
        fake_torch = types.SimpleNamespace(
            manual_seed=lambda s: calls.__setitem__("seed", s),
            use_deterministic_algorithms=lambda flag: calls.__setitem__("algos", flag), backends=backends)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), mock.patch.dict(os.environ, {}):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            self.assertIsNone(runtime.determinism_seed()) if runtime._seed is None else None
            runtime.configure_determinism(7)
            self.assertEqual(calls, {"seed": 7, "algos": True})
            self.assertFalse(backends.cudnn.benchmark)
            self.assertTrue(backends.cudnn.deterministic)
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertEqual(runtime.determinism_seed(), 7)
        runtime._seed = None

    def test_constructing_asr_does_not_touch_global_state(self):
        runtime._seed = None
        model.ASR()
        self.assertIsNone(runtime.determinism_seed())


class ThreadingTests(ModelTestCase):
    def test_model_loads_once_under_concurrent_first_calls(self):
        created = []

        def slow_pipeline(*args, **kwargs):
            time.sleep(0.05)
            created.append(1)
            return FakePipe()

        fake_torch = types.SimpleNamespace(
            float16="f16", float32="f32", cuda=types.SimpleNamespace(is_available=lambda: False))
        fake_transformers = types.SimpleNamespace(pipeline=slow_pipeline)
        clips = [self.clip(f"{i}.wav", f"c{i}") for i in range(8)]
        asr = model.ASR(device="cpu")
        results = {}

        def work(i):
            results[i] = asr.transcribe(clips[i])

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(len(created), 1)
        self.assertEqual(results, {i: f"heard:c{i}" for i in range(8)})

    def test_batches_never_overlap_and_each_caller_gets_its_own_order(self):
        pipe = FakePipe(delay=0.02)
        cache = self.dir / "shared.jsonl"
        asr = self.asr(pipe, cache=cache)
        batches = [[self.clip(f"t{t}_{i}.wav", f"t{t}_{i}") for i in range(3)] for t in range(8)]
        results = {}

        def work(t):
            results[t] = asr.transcribe_many(batches[t], batch_size=3)

        threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(pipe.max_active, 1)
        for t in range(8):
            self.assertEqual(results[t], [f"heard:t{t}_{i}" for i in range(3)])
        lines = cache.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 24)
        for line in lines:
            json.loads(line)


if __name__ == "__main__":
    unittest.main()
