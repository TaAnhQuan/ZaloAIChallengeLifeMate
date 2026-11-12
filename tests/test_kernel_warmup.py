"""Release kernel warm-up: tune on this GPU with neutral prompts, then pin (no saved profile needed)."""
import argparse
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from codes.agent import backend as backend_module
from codes.agent.backend import TransformersBackend
from codes.agent.backend_audit import config_signature
from codes.agent.backend_select import BackendChoice, build_backend
from codes.agent.benchmark import main as benchmark_main
from codes.agent.kernel_profile import WARMUP_FILLER, pin_from_warmup, pin_tuned


def config(block):
    return SimpleNamespace(all_kwargs=lambda: {"BT": block}, pre_hook=None)


def tuner(*configs):
    return SimpleNamespace(configs=list(configs), cache={}, arg_names=["x"], early_config_prune=None,
                           run=lambda *a, **k: "ran")


class FakeBackend:
    """Each warm-up prompt 'tunes' kernel a (two shapes, two choices); the long prompt also tunes kernel b."""

    def __init__(self, tuners):
        self.tuners, self.generations, self.prompts = tuners, [{"input_tokens": 1}], []

    def generate(self, messages, *, max_new_tokens, deadline):
        text = messages[0]["content"]
        self.prompts.append(text)
        long_prompt = len(text) > 10_000
        a = self.tuners["fla.ops.a"]
        a.cache[(4096 if long_prompt else 512,)] = a.configs[1 if long_prompt else 0]
        if long_prompt:
            self.tuners["fla.ops.b"].cache[(64,)] = self.tuners["fla.ops.b"].configs[1]
        self.generations.append({"input_tokens": len(text) // 10, "seconds": 0.1})
        raise RuntimeError("generation token limit reached; action not executed")


class KernelWarmupTests(unittest.TestCase):
    def patched(self, tuners):
        return (patch("codes.agent.kernel_profile.autotuners", return_value=tuners),
                patch("codes.agent.backend_audit.autotuners", return_value=tuners))

    def test_warmup_pins_first_canonical_config_and_hides_warmup_generations(self):
        tuners = {"fla.ops.a": tuner(config(8), config(16)), "fla.ops.b": tuner(config(32), config(64)),
                  "fla.ops.unused": tuner(config(1), config(2))}
        backend = FakeBackend(tuners)
        first, second = self.patched(tuners)
        with first, second:
            record = pin_from_warmup(backend)
        self.assertEqual(backend.generations, [{"input_tokens": 1}])
        self.assertTrue(all(WARMUP_FILLER in prompt for prompt in backend.prompts))
        self.assertEqual(record["kernels"], ["fla.ops.a", "fla.ops.b"])
        # key (4096,) sorts before (512,) as JSON text: the rule is canonical-key order, not speed or accuracy
        self.assertEqual(record["configs"]["fla.ops.a"], config_signature(config(16)))
        self.assertEqual(tuners["fla.ops.a"].configs, [tuners["fla.ops.a"]._lifemate_fixed_config])
        self.assertEqual(tuners["fla.ops.a"].cache, {})
        self.assertEqual(len(tuners["fla.ops.unused"].configs), 2)
        self.assertEqual(record["warmup_input_tokens"], [len(p) // 10 for p in backend.prompts])

    def test_late_tuned_kernel_is_pinned_once_and_pinned_ones_are_left_alone(self):
        tuners = {"fla.ops.a": tuner(config(8), config(16)), "fla.ops.c": tuner(config(4), config(2))}
        first, second = self.patched(tuners)
        with first, second:
            tuners["fla.ops.a"].cache[(1,)] = tuners["fla.ops.a"].configs[0]
            self.assertEqual(pin_tuned(), ["fla.ops.a"])
            self.assertEqual(pin_tuned(), [])
            tuners["fla.ops.c"].cache[(7,)] = tuners["fla.ops.c"].configs[1]
            self.assertEqual(pin_tuned(), ["fla.ops.c"])
        self.assertEqual(tuners["fla.ops.c"].configs[0].all_kwargs(), {"BT": 2})

    def test_warmup_without_any_kernel_warns_but_does_not_stop_the_release(self):
        backend = FakeBackend({"fla.ops.a": tuner(config(8), config(16)), "fla.ops.b": tuner(config(32), config(64))})
        empty = {}
        first, second = self.patched(empty)
        with first, second, patch("builtins.print") as printed:
            record = pin_from_warmup(backend)
        self.assertEqual(record["kernels"], [])
        self.assertIn("WARNING", printed.call_args[0][0])

    def test_backend_flag_plumbing(self):
        seen = {}
        namespace = argparse.Namespace(model="qwen3.5", constrain_json=True, kernel_profile=None, kernel_warmup=True)
        with patch.object(backend_module, "TransformersBackend", side_effect=lambda *a, **k: seen.update(k)):
            build_backend(namespace, BackendChoice("transformers", None, None, None))
        self.assertTrue(seen["kernel_warmup"])
        with self.assertRaisesRegex(ValueError, "either"):
            TransformersBackend("qwen3.5", kernel_profile="x.json", kernel_warmup=True)
        with self.assertRaises(ValueError):
            build_backend(namespace, BackendChoice("ollama", "tag", {}, "http://localhost"))
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            benchmark_main(["--kernel-warmup", "--kernel-profile", "x.json"])

    def test_docker_entrypoint_enables_warmup_for_transformers(self):
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / "docker/predict.py").read_text(encoding="utf-8")
        self.assertIn('kernel_warmup=BACKEND == "transformers"', source)


if __name__ == "__main__":
    unittest.main()
