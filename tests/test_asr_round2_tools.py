"""ASR round-2 tools: audio shifts, scoring, n-best oracle, prompt coverage, decoding patch, hash cache."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from training_code.asr_round2 import shift_audio as sa
from training_code.asr_round2.common import HashCache, read_jsonl, write_jsonl
from training_code.asr_round2.decode_manifest import patch_beams
from training_code.asr_round2.prompt_coverage import coverage
from training_code.asr_round2.score_hyp import score_nbest, score_rows


def tone(seconds=1.0, hz=220.0):
    t = np.arange(int(seconds * sa.SR)) / sa.SR
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


class ShiftTests(unittest.TestCase):
    def test_every_condition_is_deterministic_and_bounded(self):
        x = tone()
        for cond in sa.CONDITIONS:
            with self.subTest(cond=cond):
                a = sa.apply_condition(x, cond, np.random.default_rng(1))
                b = sa.apply_condition(x, cond, np.random.default_rng(1))
                np.testing.assert_array_equal(a, b)
                self.assertEqual(a.dtype, np.float32)
                self.assertLessEqual(float(np.abs(a).max()), 1.0)

    def test_noise_depends_on_the_seed(self):
        x = tone()
        a = sa.apply_condition(x, "noise15", np.random.default_rng(1))
        b = sa.apply_condition(x, "noise15", np.random.default_rng(2))
        self.assertFalse(np.array_equal(a, b))

    def test_noise_level_matches_the_requested_snr(self):
        x = tone(4.0)
        for snr in (15, 10):
            y = sa.apply_condition(x, f"noise{snr}", np.random.default_rng(0))
            measured = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
            self.assertAlmostEqual(measured, snr, delta=1.0)

    def test_lengths(self):
        x = tone(1.0)
        n = len(x)
        for cond in ("noise15", "noise10", "reverb", "codec"):
            self.assertEqual(len(sa.apply_condition(x, cond, np.random.default_rng(0))), n, cond)
        self.assertAlmostEqual(len(sa.apply_condition(x, "speed090", np.random.default_rng(0))) / n, 1 / 0.9, places=2)
        self.assertAlmostEqual(len(sa.apply_condition(x, "speed110", np.random.default_rng(0))) / n, 1 / 1.1, places=2)

    def test_codec_changes_the_signal_and_reverb_keeps_loudness(self):
        x = tone()
        self.assertFalse(np.allclose(x, sa.apply_condition(x, "codec", np.random.default_rng(0)), atol=1e-3))
        y = sa.apply_condition(x, "reverb", np.random.default_rng(0))
        self.assertAlmostEqual(float(np.sqrt(np.mean(y ** 2))), float(np.sqrt(np.mean(x ** 2))), delta=0.02)

    def test_unknown_condition(self):
        with self.assertRaises(ValueError):
            sa.apply_condition(tone(), "echo", np.random.default_rng(0))

    def test_seeds(self):
        self.assertEqual(sa.seed_for("abc", "reverb", 0), sa.seed_for("abc", "reverb", 0))
        self.assertNotEqual(sa.seed_for("abc", "reverb", 0), sa.seed_for("abc", "codec", 0))
        self.assertNotEqual(sa.seed_for("abc", "reverb", 0), sa.seed_for("abc", "reverb", 1))
        picks = {sa.mixed_condition(hashlib.sha256(str(i).encode()).hexdigest()) for i in range(200)}
        self.assertEqual(picks, set(sa.CONDITIONS))


class BuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        (self.data / "train" / "audio").mkdir(parents=True)
        self.rows = []
        for i in range(6):
            path = self.data / "train" / "audio" / f"s{i}.wav"
            wavfile.write(str(path), sa.SR, (tone(0.5, 200 + 30 * i) * 32767).astype(np.int16))
            self.rows.append({"id": f"s{i}", "kind": "request", "turn_index": None, "audio": str(path), "text": f"t{i}"})
        self.out = self.root / "shifted"

    def build(self, **kw):
        return sa.build(self.rows, "set", self.out, data_root=self.data, cache=HashCache(), log=lambda *_: None, **kw)

    def test_builds_all_manifests_and_leaves_originals_alone(self):
        before = {r["audio"]: Path(r["audio"]).read_bytes() for r in self.rows}
        manifests = self.build()
        self.assertEqual(set(manifests), set(sa.CONDITIONS) | {"mixed"})
        for cond in sa.CONDITIONS:
            rows = read_jsonl(manifests[cond])
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in self.rows])
            self.assertTrue(all(Path(r["audio"]).is_file() and r["condition"] == cond for r in rows))
        self.assertEqual({r["audio"]: Path(r["audio"]).read_bytes() for r in self.rows}, before)

    def test_mixed_has_one_condition_per_clip_in_clip_order(self):
        mixed = read_jsonl(self.build()["mixed"])
        self.assertEqual([r["id"] for r in mixed], [r["id"] for r in self.rows])
        cache = HashCache()
        for row, source in zip(mixed, self.rows):
            self.assertEqual(row["condition"], sa.mixed_condition(cache.sha(source["audio"])))

    def test_mixed_only_renders_just_what_is_needed(self):
        manifests = self.build(per_condition=False)
        self.assertEqual(list(manifests), ["mixed"])
        wavs = list((self.out / "set").rglob("*.wav"))
        self.assertEqual(len(wavs), len(self.rows))

    def test_rerun_reproduces_identical_files(self):
        first = self.build()
        snapshot = {p: p.read_bytes() for p in (self.out / "set").rglob("*.wav")}
        for p in snapshot:
            p.unlink()
        self.build()
        self.assertEqual({p: p.read_bytes() for p in (self.out / "set").rglob("*.wav")}, snapshot)
        self.assertEqual(first.keys(), self.build().keys())

    def test_refuses_to_write_inside_organizer_data(self):
        with self.assertRaises(SystemExit):
            sa.build(self.rows, "set", self.data / "shifted", data_root=self.data, cache=HashCache(), log=lambda *_: None)


RECORDS = {
    "s1": {"id": "s1", "context": {"user_profile": {"name": "Em Linh", "city": "Đà Nẵng"}},
           "history": [{"role": "user", "audio_text": "Gọi anh Long Hải giúp tôi"},
                       {"role": "assistant", "text": "Đã gọi Anh Long Hải.",
                        "tool_calls": [{"name": "contacts.search", "arguments": {"query": "Anh Long Hải"}}],
                        "tool_results": [{"ok": True}]}],
           "label": {"tool_calls": [{"name": "contacts.search", "arguments": {"query": "Anh Long Hải"}},
                                    {"name": "x", "arguments": {"note": "mua sữa"}}]}},
    "s2": {"id": "s2", "context": {"user_profile": {}}, "history": [],
           "label": {"tool_calls": [{"name": "contacts.search", "arguments": {"query": "Sếp Dũng"}}]}},
}


class ScoreTests(unittest.TestCase):
    def rows(self):
        return [
            {"id": "s1", "kind": "request", "turn_index": None, "ref": "Gọi lại Anh Long Hải lúc 8 giờ kém 15",
             "hyp": "gọi lại anh long hải lúc tám giờ mười lăm"},
            {"id": "s2", "kind": "request", "turn_index": None, "ref": "Nhắn Sếp Dũng", "hyp": "nhắn sếp dung"},
            {"id": "s1", "kind": "history", "turn_index": 0, "ref": "Gọi anh Long Hải giúp tôi", "hyp": "gọi anh long hải giúp tôi"},
        ]

    def test_scores_and_slots(self):
        score = score_rows(self.rows(), RECORDS)
        req, hist, allc = (score["sets"][k] for k in ("request", "history", "all"))
        self.assertEqual((req["clips"], hist["clips"], allc["clips"]), (2, 1, 3))
        self.assertEqual(hist["norm_edits"], 0)
        self.assertEqual(req["literal_total"], 2)               # Anh Long Hải and Sếp Dũng ("mua sữa" is not in the transcript)
        self.assertEqual(req["literal_exact"], 1)
        self.assertEqual((req["span_total"], req["span_ok"]), (1, 0))
        self.assertGreater(req["crit_wrong"], 0)
        self.assertEqual([(s["id"], s["norm_edits"]) for s in score["per_sample"]], [("s1", 1), ("s2", 1)])   # tie: by id
        self.assertIn("contacts.search.query", score["slots_by_key"])

    def test_raw_wer_matches_the_project_metric(self):
        from codes.asr_tools.metrics import _edits, normalize
        rows = self.rows()
        score = score_rows(rows, RECORDS)
        total = sum(_edits(normalize(r["ref"]).split(), normalize(r["hyp"]).split()) for r in rows)
        self.assertEqual(score["sets"]["all"]["raw_edits"], total)

    def test_nbest_oracle(self):
        rows = [{"id": "s2", "kind": "request", "turn_index": None, "ref": "Nhắn Sếp Dũng", "hyp": "nhắn sếp dung",
                 "nbest": ["nhắn sếp dung", "nhắn sếp dũng", "nhắn sếp dùng"]}]
        n = score_nbest(rows, RECORDS)
        self.assertEqual(n["oracle_norm_wer"], 0.0)
        self.assertEqual(n["oracle_literal_exact_rate"], 1.0)
        self.assertEqual(n["top1_equals_pipeline"], 1.0)
        self.assertEqual(n["candidates"], 3)

    def test_score_without_nbest_has_no_oracle_section(self):
        self.assertNotIn("nbest", score_rows(self.rows(), RECORDS))


class CoverageTests(unittest.TestCase):
    def test_names_in_history_are_covered_and_empty_history_is_not(self):
        manifest = [{"id": "s1", "kind": "request", "text": "Gọi lại Anh Long Hải lúc 8 giờ"},
                    {"id": "s2", "kind": "request", "text": "Nhắn Sếp Dũng"},
                    {"id": "s1", "kind": "history", "text": "ignored"}]
        cov = coverage(manifest, RECORDS)
        self.assertEqual(cov["with_history"]["slots"], 1)
        self.assertEqual(cov["with_history"]["slots_strict"], 1)
        self.assertEqual(cov["no_history"]["slots"], 1)
        self.assertEqual(cov["no_history"]["slots_strict"], 0)
        self.assertEqual(cov["all"]["requests"], 2)


class SmallToolTests(unittest.TestCase):
    def test_beams_patch_changes_only_this_instance(self):
        class Fake:
            def _generate_kwargs(self):
                return {"num_beams": 1, "language": "vi"}
        a, b = Fake(), Fake()
        patch_beams(a, 5)
        self.assertEqual(a._generate_kwargs(), {"num_beams": 5, "language": "vi"})
        self.assertEqual(b._generate_kwargs()["num_beams"], 1)

    def test_beams_one_leaves_the_library_untouched(self):
        class Fake:
            def _generate_kwargs(self):
                return {"num_beams": 1}
        fake = Fake()
        patch_beams(fake, 1)
        self.assertNotIn("_generate_kwargs", vars(fake))

    def test_hash_cache_detects_changed_files(self):
        with tempfile.TemporaryDirectory() as d:
            f, cache_file = Path(d) / "x.wav", Path(d) / "cache.json"
            f.write_bytes(b"one")
            c = HashCache(cache_file)
            first = c.sha(f)
            c.save()
            self.assertEqual(HashCache(cache_file).sha(f), first)
            f.write_bytes(b"two!")
            self.assertNotEqual(HashCache(cache_file).sha(f), first)

    def test_read_hyp_drops_repeated_clips(self):
        from training_code.asr_round2.common import read_hyp
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.jsonl"
            row = {"id": "a", "kind": "request", "turn_index": None, "hyp": "x"}
            write_jsonl(p, [row, {**row, "hyp": "later copy"}, {**row, "kind": "history", "turn_index": 0}])
            rows = read_hyp(p)
            self.assertEqual([(r["kind"], r["hyp"]) for r in rows], [("request", "x"), ("history", "x")])

    def test_second_writer_on_the_same_output_is_refused_and_lock_is_released(self):
        from training_code.asr_round2.common import OutputLock
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "hyp.jsonl"
            with OutputLock(out):
                with self.assertRaises(SystemExit):
                    with OutputLock(out):
                        pass
            with OutputLock(out):                          # free again after the first writer ended
                pass

    def test_jsonl_round_trip_keeps_unicode(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            write_jsonl(p, [{"t": "Sếp Dũng"}])
            self.assertIn("Sếp Dũng", p.read_text(encoding="utf-8"))
            self.assertEqual(read_jsonl(p), [{"t": "Sếp Dũng"}])


if __name__ == "__main__":
    unittest.main()
