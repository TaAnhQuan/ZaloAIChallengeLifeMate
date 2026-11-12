"""LLM precision setting (decision D4): nf4 stays the default; bf16 is opt-in."""
import argparse
import unittest
from unittest.mock import patch

from codes.agent import backend as backend_module
from codes.agent.backend import PRECISIONS, TransformersBackend
from codes.agent.backend_select import BackendChoice, build_backend
from codes.agent.benchmark import main as benchmark_main


def args(**kwargs):
    return argparse.Namespace(model="qwen3.5", constrain_json=True, kernel_profile=None, **kwargs)


class PrecisionTests(unittest.TestCase):
    def built_with(self, namespace):
        seen = {}
        with patch.object(backend_module, "TransformersBackend",
                          side_effect=lambda *a, **k: seen.update(k) or "backend"):
            build_backend(namespace, BackendChoice("transformers", None, None, None))
        return seen["precision"]

    def test_default_is_nf4_and_bf16_is_passed_through(self):
        self.assertEqual(self.built_with(args()), "nf4")
        self.assertEqual(self.built_with(args(precision="bf16")), "bf16")
        self.assertEqual(PRECISIONS, ("nf4", "bf16"))

    def test_unknown_precision_fails_before_loading_anything(self):
        with self.assertRaisesRegex(ValueError, "precision"):
            TransformersBackend("qwen3.5", precision="int8")

    def test_benchmark_rejects_unknown_precision(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            benchmark_main(["--precision", "fp8"])


if __name__ == "__main__":
    unittest.main()
