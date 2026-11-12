"""Optional grammar behavior tests; base suite requires no inference packages."""
import importlib.util
import json
import math
import unittest

from codes.agent.constraints import ACTION_SCHEMA, JsonActionDecoder


@unittest.skipUnless(importlib.util.find_spec("lmformatenforcer"), "optional inference dependency")
class ConstraintTests(unittest.TestCase):
    def accepts(self, text):
        from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
        config = CharacterLevelParserConfig()
        config.alphabet += "nhớmangtàiliệuĐặng"
        parser = JsonSchemaParser(ACTION_SCHEMA, config=config)
        for char in text:
            if char not in parser.get_allowed_characters():
                return False
            parser = parser.add_character(char)
        return parser.can_end()

    def test_calls_keep_unicode_and_nested_arguments(self):
        value = {"action": "call", "name": "sms.send", "arguments": {
            "content": "nhớ mang tài liệu", "items": [{"id": "c1", "quantity": 2}], "flag": False}}
        self.assertTrue(self.accepts(json.dumps(value, ensure_ascii=False)))

    def test_finish_cannot_add_answer_or_call_fields(self):
        self.assertTrue(self.accepts('{"action":"finish"}'))
        for value in ('{"action":"finish","text":"done"}',
                      '{"action":"finish","name":"sms.send"}', 'Đã gửi tin nhắn.'):
            with self.subTest(value=value):
                self.assertFalse(self.accepts(value))

    def test_truncated_or_multiple_actions_cannot_finish(self):
        self.assertFalse(self.accepts('{"action":"call","name":"sms.send","arguments":'))
        self.assertFalse(self.accepts('{"action":"finish"}{"action":"finish"}'))

    def test_arguments_must_be_an_object(self):
        for argument in ('null', '[]', '"hello"'):
            with self.subTest(argument=argument):
                self.assertFalse(self.accepts('{"action":"call","name":"sms.send","arguments":'
                                              + argument + '}'))

    def test_generation_eos_overrides_different_tokenizer_eos(self):
        pieces = list(dict.fromkeys('0{"action":finish}callname ')) + ["<model_eos>", "<tokenizer_eos>"]

        class Tokenizer:
            eos_token_id = len(pieces) - 1
            all_special_ids = [len(pieces) - 2, len(pieces) - 1]
            def __len__(self): return len(pieces)
            def encode(self, text, **kwargs): return [pieces.index(c) for c in text]
            def decode(self, ids): return "".join(pieces[i] for i in ids)

        class Prefix:
            def __init__(self, ids): self.ids = ids
            def tolist(self): return self.ids

        tokenizer = Tokenizer()
        model_eos = len(pieces) - 2
        decoder = JsonActionDecoder(tokenizer, eos_token_id=model_eos)
        callback = decoder.new_prefix_function()
        prefix = [999]  # opaque prompt; never parsed as generated action text
        for token in tokenizer.encode('{"action":"finish"}'):
            self.assertIn(token, callback(0, Prefix(prefix)))
            prefix.append(token)
        allowed = callback(0, Prefix(prefix))
        self.assertIn(model_eos, allowed)
        self.assertNotIn(tokenizer.eos_token_id, allowed)


@unittest.skipUnless(importlib.util.find_spec("lmformatenforcer") and importlib.util.find_spec("torch"),
                     "optional inference dependency")
class ProcessorTests(unittest.TestCase):
    """The fast processor must give the same scores as transformers' prefix-constrained processor."""

    def test_matches_prefix_constrained_processor_token_by_token(self):
        import torch
        from transformers.generation.logits_process import PrefixConstrainedLogitsProcessor
        pieces = list(dict.fromkeys('0{"action":finish}callname ')) + ["<model_eos>"]

        class Tokenizer:
            eos_token_id = len(pieces) - 1
            all_special_ids = [len(pieces) - 1]
            def __len__(self): return len(pieces)
            def encode(self, text, **kwargs): return [pieces.index(c) for c in text]
            def decode(self, ids): return "".join(pieces[i] for i in ids)

        tokenizer = Tokenizer()
        decoder = JsonActionDecoder(tokenizer)
        fast = decoder.new_logits_processor()
        reference = PrefixConstrainedLogitsProcessor(decoder.new_prefix_function(), num_beams=1)
        generator = torch.Generator().manual_seed(0)
        sequence = [7, 3]  # opaque prompt
        for token in tokenizer.encode('{"action":"finish"}') + [tokenizer.eos_token_id]:
            input_ids = torch.tensor([sequence])
            scores = torch.randn(1, len(pieces) + 3, generator=generator)  # model vocab may exceed the tokenizer's
            self.assertTrue(torch.equal(fast(input_ids, scores.clone()), reference(input_ids, scores.clone())))
            sequence.append(token)
        everything_masked = torch.full((1, len(pieces) + 3), -math.inf)
        self.assertTrue(torch.equal(fast(torch.tensor([sequence[:3]]), everything_masked.clone()),
                                    reference(torch.tensor([sequence[:3]]), everything_masked.clone())))


if __name__ == "__main__":
    unittest.main()
