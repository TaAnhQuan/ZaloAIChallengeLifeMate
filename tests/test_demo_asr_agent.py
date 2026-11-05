import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from codes.demos.asr_agent.tools import MODES, build_tools, find_audio, resolve_audio, transcribe_paths

try:
    import langchain_core  # noqa: F401
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


class FakeASR:
    def __init__(self, delay=0.0):
        self.calls = []
        self.delay = delay
        self.threads = set()
        self._lock = threading.Lock()

    def transcribe_many(self, paths, batch_size=8):
        time.sleep(self.delay)
        with self._lock:
            self.calls.append(("many", len(paths), batch_size))
            self.threads.add(threading.get_ident())
        return [f"text:{Path(p).stem}" for p in paths]

    def transcribe(self, path):
        return self.transcribe_many([path], batch_size=1)[0]


class DemoToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        split = self.root / "public_test"
        for name in ("a", "b", "c", "d"):
            clip = split / "audio" / name / f"{name}.wav"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"RIFF")
        records = [
            {"id": "public_a", "audio": "audio/a/a.wav", "audio_text": "SECRET GOLD", "history": [
                {"role": "user", "audio": "audio/b/b.wav", "audio_text": "SECRET GOLD"},
                {"role": "assistant", "text": "hi"},
                {"role": "user", "audio": "audio/c/c.wav"}]},
            {"id": "public_b", "audio": "audio/d/d.wav", "history": []},
        ]
        (split / "public_test.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        self.paths = [resolve_audio(self.root, f"public_test/audio/{n}/{n}.wav") for n in "abcd"]

    def test_find_audio_returns_paths_with_history_index_and_no_gold_text(self):
        found = find_audio(self.root, "public_test", "public_a")
        self.assertEqual(found["final"], "public_test/audio/a/a.wav")
        self.assertEqual(found["history"], [{"turn_index": 0, "path": "public_test/audio/b/b.wav"},
                                            {"turn_index": 2, "path": "public_test/audio/c/c.wav"}])
        self.assertNotIn("SECRET", json.dumps(found))

    def test_find_audio_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            find_audio(self.root, "other", "public_a")
        with self.assertRaises(ValueError):
            find_audio(self.root, "public_test", "../x")
        with self.assertRaises(KeyError):
            find_audio(self.root, "public_test", "public_zzz")

    def test_resolve_audio_stays_inside_the_data_root_and_wav(self):
        outside = Path(self.tmp.name).parent / "x.wav"
        for bad in (str(outside), "../x.wav", "public_test/public_test.jsonl", "public_test/audio/zz/zz.wav"):
            with self.assertRaises((ValueError, FileNotFoundError)):
                resolve_audio(self.root, bad)

    def test_every_mode_returns_the_same_texts_in_order(self):
        expected = [f"text:{n}" for n in "abcd"]
        for mode in MODES:
            out = transcribe_paths(FakeASR(), self.paths, mode=mode, workers=3)
            self.assertEqual([r["text"] for r in out["results"]], expected, mode)
            self.assertEqual(out["clips"], 4)

    def test_modes_use_the_library_as_documented(self):
        single, batch, threads = FakeASR(), FakeASR(delay=0.02), FakeASR(delay=0.02)
        transcribe_paths(single, self.paths, "single")
        self.assertEqual(single.calls, [("many", 1, 1)] * 4)
        transcribe_paths(batch, self.paths, "batch")
        self.assertEqual(batch.calls, [("many", 4, 4)])
        out = transcribe_paths(threads, self.paths, "threads", workers=4)
        self.assertEqual(out["workers"], 4)
        self.assertGreater(len(threads.threads), 1)

    def test_empty_input_and_bad_arguments(self):
        self.assertEqual(transcribe_paths(FakeASR(), [], "batch")["results"], [])
        with self.assertRaises(ValueError):
            transcribe_paths(FakeASR(), self.paths, "nope")
        with self.assertRaises(ValueError):
            transcribe_paths(FakeASR(), self.paths, "threads", workers=0)

    @unittest.skipUnless(HAS_LANGCHAIN, "langchain-core not installed")
    def test_langchain_tools_work_and_report_errors_as_text(self):
        tools = {t.name: t for t in build_tools(FakeASR(), self.root)}
        self.assertEqual(set(tools), {"find_sample_audio", "transcribe_audio"})
        found = json.loads(tools["find_sample_audio"].invoke({"split": "public_test", "sample_id": "public_a"}))
        out = json.loads(tools["transcribe_audio"].invoke(
            {"paths": [found["final"]] + [h["path"] for h in found["history"]], "mode": "threads", "workers": 2}))
        self.assertEqual([r["text"] for r in out["results"]], ["text:a", "text:b", "text:c"])
        self.assertEqual(out["results"][0]["path"], "public_test/audio/a/a.wav")
        self.assertTrue(tools["transcribe_audio"].invoke({"paths": ["../../etc/x.wav"]}).startswith("ERROR"))
        self.assertTrue(tools["find_sample_audio"].invoke(
            {"split": "public_test", "sample_id": "nope"}).startswith("ERROR"))


if __name__ == "__main__":
    unittest.main()
