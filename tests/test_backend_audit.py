from types import SimpleNamespace
import unittest

from codes.agent.backend_audit import config_signature, digest_json, state_digest, tensor_digest


class BackendAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ModuleNotFoundError:
            raise unittest.SkipTest("tensor fingerprints require optional PyTorch")
        cls.torch = torch

    def test_tensor_hash_independent_of_copy_chunk_size(self):
        value = self.torch.arange(31, dtype=self.torch.float32)
        self.assertEqual(tensor_digest(value, self.torch, chunk_bytes=4),
                         tensor_digest(value, self.torch, chunk_bytes=1024))

    def test_bfloat_scalar_empty_and_noncontiguous_tensors(self):
        torch = self.torch
        for value in (torch.tensor(3., dtype=torch.bfloat16), torch.empty(0), torch.arange(12).reshape(3, 4).T):
            with self.subTest(shape=list(value.shape)):
                self.assertEqual(tensor_digest(value, torch)["sha256"],
                                 tensor_digest(value.contiguous(), torch)["sha256"])

    def test_shape_dtype_and_quantization_metadata_affect_hash(self):
        torch = self.torch
        flat = torch.arange(4, dtype=torch.uint8)
        self.assertNotEqual(tensor_digest(flat, torch)["sha256"], tensor_digest(flat.reshape(2, 2), torch)["sha256"])
        self.assertNotEqual(tensor_digest(flat, torch)["sha256"], tensor_digest(flat.float(), torch)["sha256"])
        state = {"packed": flat, "absmax": torch.tensor([1., 2.])}
        before = state_digest(state, torch)["sha256"]
        state["absmax"][0] = 3
        self.assertNotEqual(before, state_digest(state, torch)["sha256"])

    def test_state_hash_order_independent_and_counts_actual_bytes(self):
        torch = self.torch
        state = {"z": torch.ones(2, dtype=torch.uint8), "a": torch.ones(3, dtype=torch.float32)}
        a = state_digest(state, torch)
        b = state_digest(dict(reversed(list(state.items()))), torch)
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual(a["bytes"], 14)

    def test_kernel_signature_preserves_options_and_hook_identity(self):
        config = SimpleNamespace(all_kwargs=lambda: {"BK": 64, "num_warps": 4}, pre_hook=None)
        signature = config_signature(config)
        self.assertEqual(signature, {"options": {"BK": 64, "num_warps": 4}, "pre_hook": None})
        self.assertNotEqual(digest_json(signature), digest_json({**signature, "options": {"BK": 32}}))


if __name__ == "__main__":
    unittest.main()
