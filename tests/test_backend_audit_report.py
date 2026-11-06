import copy
import unittest

from codes.evaluation.backend_audit_report import analyze


class AuditReportTests(unittest.TestCase):
    def fixture(self):
        audit = {"state": {"sha256": "weights", "tensors": {"layer": {"sha256": "w"}}},
                 "model_config_sha256": "m", "generation_config_sha256": "g", "runtime": {"gpu": "fixture"}}
        provenance = [{"llm": {"audit": copy.deepcopy(audit)}} for _ in range(2)]
        rows = []
        for boot in (0, 1):
            configs = {"kernels": {"fla.kernel": {"entries": [{"key": [1, "bf16"],
                "config": {"num_warps": 4 if boot == 0 else 8}}]}}}
            rows.append({"id": "dev", "boot": boot, "output": '{"value":%d}' % boot,
                "generations": [{"audit": {"prompt_sha256": "p", "inputs": {"sha256": "t"},
                    "prefill": {"last_logits": {"sha256": "l" + str(boot)}, "kernels": configs}}}]})
        return provenance, rows

    def test_separates_weights_inputs_logits_and_kernel_choices(self):
        provenance, rows = self.fixture()
        result = analyze(provenance, rows)
        self.assertTrue(result["loaded_state_identical"])
        self.assertEqual(result["changed_state_entries_vs_boot0"], {"1": []})
        case = result["cases"]["dev"]
        self.assertTrue(case["tokenized_inputs_identical"])
        self.assertEqual(case["unique_prefill_logits"], 2)
        self.assertEqual(case["unique_semantic_outputs"], 2)
        self.assertEqual(len(case["changed_prefill_kernel_configs_vs_boot0"]["1"]), 1)

    def test_changed_weight_scales_not_blameable_on_input_or_kernels(self):
        provenance, rows = self.fixture()
        provenance[1]["llm"]["audit"]["state"] = {"sha256": "new", "tensors": {"scale": {"sha256": "s"}}}
        result = analyze(provenance, rows)
        self.assertFalse(result["loaded_state_identical"])
        self.assertEqual(result["changed_state_entries_vs_boot0"]["1"], ["layer", "scale"])


if __name__ == "__main__":
    unittest.main()
