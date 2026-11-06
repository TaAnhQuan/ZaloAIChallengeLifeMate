import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from codes.agent.backend_audit import config_signature
from codes.agent.kernel_profile import capture, check_coverage, pin, validate


class KernelProfileTests(unittest.TestCase):
    def fixture(self):
        config = SimpleNamespace(all_kwargs=lambda: {"BT": 8}, pre_hook=None)
        provenance = {"model_id": "qwen", "revision": "revision", "audit": {
            "state": {"sha256": "weights"}, "model_config_sha256": "model",
            "generation_config_sha256": "generation", "runtime": {
                "packages": {"triton": "3.3.1"}, "gpu": "fixture",
                "environment": {"FLA_CACHE_MODE": None, "FLA_CONFIG_DIR": None,
                                "TRITON_CACHE_DIR": "/tmp/first"}}}}
        snapshot = {"kernels": {"fla.ops.test.kernel": {"entries": [
            {"key": [2], "config": config_signature(config)}]}}}
        return config, provenance, capture(provenance, snapshot)

    def test_scope_rejects_changed_weights_gpu_versions_and_math_flags(self):
        _, provenance, profile = self.fixture()
        validate(profile, provenance)
        for field, value in (("state", {"sha256": "different"}),
                             ("runtime", {**provenance["audit"]["runtime"], "gpu": "A30"})):
            changed = copy.deepcopy(provenance)
            changed["audit"][field] = value
            with self.assertRaises(ValueError):
                validate(profile, changed)
        changed = copy.deepcopy(provenance)
        changed["audit"]["runtime"]["packages"]["triton"] = "3.5"
        with self.assertRaises(ValueError):
            validate(profile, changed)

    def test_compile_cache_location_does_not_change_math_scope(self):
        _, provenance, profile = self.fixture()
        provenance["audit"]["runtime"]["environment"]["TRITON_CACHE_DIR"] = "/tmp/other"
        validate(profile, provenance)

    def test_pin_preserves_candidate_hook_and_rejects_unsupported_geometry(self):
        config, _, _ = self.fixture()
        calls = []
        tuner = SimpleNamespace(configs=[config], cache={"old": config}, arg_names=["x"],
            early_config_prune=lambda configs, args, **kw: configs if args["x"] == 128 else [],
            run=lambda *args, **kwargs: calls.append(args) or "result")
        pin(tuner, config_signature(config))
        self.assertIs(tuner.configs[0], config)
        self.assertEqual(tuner.cache, {})
        self.assertEqual(tuner.run(128), "result")
        with self.assertRaises(ValueError):
            tuner.run(64)
        self.assertEqual(calls, [(128,)])

    def test_missing_or_duplicate_candidates_fail_without_mutation(self):
        config, _, _ = self.fixture()
        for candidates in ([], [config, config]):
            tuner = SimpleNamespace(configs=candidates, cache={"keep": config})
            with self.assertRaises(ValueError):
                pin(tuner, config_signature(config))
            self.assertIn("keep", tuner.cache)

    def test_new_unprofiled_tuning_blocks_generated_action(self):
        tuners = {"known": SimpleNamespace(cache={}), "new": SimpleNamespace(cache={"key": "config"})}
        with patch("codes.agent.kernel_profile.autotuners", return_value=tuners):
            with self.assertRaises(RuntimeError):
                check_coverage(["known"])
            check_coverage(["known", "new"])


if __name__ == "__main__":
    unittest.main()
