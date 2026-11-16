"""Prefix-cache logic of TransformersBackend with a fake tokenizer and model (no GPU, no weights)."""
import time
import unittest

try:
    import torch
    from torch.nn.attention import SDPBackend
    from codes.agent.backend import TransformersBackend
except Exception:                                   # pragma: no cover - torch missing
    torch = None


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.tensor([[ord(c) for c in text]])}

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(int(t)) for t in tokens)


class FakeModel:
    def __init__(self):
        self.forward_calls, self.generate_calls = [], []

    def __call__(self, input_ids, use_cache, logits_to_keep):
        self.forward_calls.append(input_ids.shape[-1])
        return type("Out", (), {"past_key_values": {"len": input_ids.shape[-1], "mutated": False}})()

    def generate(self, input_ids=None, attention_mask=None, **kwargs):
        self.generate_calls.append(kwargs.get("past_key_values"))
        cache = kwargs.get("past_key_values")
        if cache is not None:
            cache["mutated"] = True                 # a shared cache would show this on the stored copy
        return torch.cat([input_ids, torch.tensor([[ord("x")]])], dim=-1)


def make_backend(prefix_cache=True):
    backend = object.__new__(TransformersBackend)
    backend.torch = torch
    backend.tokenizer = FakeTokenizer()
    backend.model = FakeModel()
    backend.json_decoder = None
    backend.audit = False
    backend.prefix_cache = prefix_cache
    backend._prefix, backend._prefix_n = None, None
    backend.prefix_stats = {"built": 0, "reused": 0, "fallback": 0}
    backend.device = "cpu"
    backend.sdpa_policy = "auto"
    backend.context_limit = 16384
    backend.kernel_profile = None
    backend.kernel_warmup = False
    backend.generations = []
    backend._sync = lambda: None
    return backend


def full_ids(backend, messages):
    return backend.tokenizer(backend.tokenizer.apply_chat_template(messages, add_generation_prompt=True))["input_ids"]


@unittest.skipIf(torch is None, "torch not installed")
class PrefixCacheTests(unittest.TestCase):
    initial = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "REQ"}]
    allowed = [SDPBackend.MATH] if torch is not None else []

    def test_begin_sample_off_when_disabled(self):
        backend = make_backend(prefix_cache=False)
        backend.begin_sample(2)
        self.assertIsNone(backend._prefix_n)

    def test_builds_once_and_reuses_within_a_sample(self):
        backend = make_backend()
        backend.begin_sample(2)
        turn2 = self.initial + [{"role": "assistant", "content": "A1"}, {"role": "user", "content": "R1"}]
        c1, n1, _ = backend._prefix_cache_for(self.initial, full_ids(backend, self.initial), self.allowed)
        c2, n2, s2 = backend._prefix_cache_for(turn2, full_ids(backend, turn2), self.allowed)
        self.assertEqual(backend.model.forward_calls, [n1])          # one prefill only
        self.assertEqual((n1, n2), (len("<system>SYS</><user>REQ</>"),) * 2)
        self.assertEqual(backend.prefix_stats, {"built": 1, "reused": 1, "fallback": 0})
        self.assertEqual(s2, 0.0)

    def test_new_sample_rebuilds(self):
        backend = make_backend()
        backend.begin_sample(2)
        backend._prefix_cache_for(self.initial, full_ids(backend, self.initial), self.allowed)
        other = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "OTHER"}]
        backend.begin_sample(2)
        backend._prefix_cache_for(other, full_ids(backend, other + [{"role": "assistant", "content": "z"}]), self.allowed)
        self.assertEqual(backend.prefix_stats["built"], 2)

    def test_mismatching_prefix_falls_back(self):
        backend = make_backend()
        backend.begin_sample(2)
        changed = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "REQ!"}]  # full prompt differs
        ids = full_ids(backend, self.initial + [{"role": "assistant", "content": "A"}])
        cache, n, _ = backend._prefix_cache_for(changed, ids, self.allowed)
        self.assertIsNone(cache)
        self.assertEqual(backend.prefix_stats["fallback"], 1)
        self.assertEqual(backend.model.forward_calls, [])

    def test_prefix_as_long_as_prompt_falls_back(self):
        backend = make_backend()
        backend.begin_sample(2)
        ids = backend.tokenizer(backend.tokenizer.apply_chat_template(self.initial))["input_ids"]
        cache, _, _ = backend._prefix_cache_for(self.initial, ids, self.allowed)
        self.assertIsNone(cache)

    def test_generate_gets_a_copy_so_the_stored_prefix_stays_clean(self):
        backend = make_backend()
        backend.begin_sample(2)
        for turn in range(2):
            messages = self.initial + [{"role": "assistant", "content": "A"}] * turn
            ids = full_ids(backend, messages)
            cache, _, _ = backend._prefix_cache_for(messages, ids, self.allowed)
            backend.model.generate(input_ids=ids, past_key_values=cache)
        self.assertFalse(backend._prefix[1]["mutated"])
        self.assertTrue(backend.model.generate_calls[0]["mutated"])

    def test_audit_and_prefix_cache_are_exclusive(self):
        with self.assertRaises(ValueError):
            TransformersBackend("qwen3.5", audit=True, prefix_cache=True)

    def test_generate_records_prefix_fields_and_matches_uncached_text(self):
        for prefix in (True, False):
            backend = make_backend(prefix_cache=prefix)
            backend.begin_sample(2)
            out = backend.generate(self.initial + [{"role": "assistant", "content": "A"}],
                                   max_new_tokens=8, deadline=time.monotonic() + 60)
            self.assertEqual(out, "x")
            record = backend.generations[-1]
            self.assertEqual("prefix_cached_tokens" in record, prefix)
            if prefix:
                self.assertEqual(record["prefix_cached_tokens"], len("<system>SYS</><user>REQ</>"))


if __name__ == "__main__":
    unittest.main()
