"""Optional JSON action constraints; semantics remain with organizer validation.

Uses LM Format Enforcer's public low-level API. Its Transformers bridge imports
tokenization_utils, which is absent from our Transformers 5 runtime.

Speed: inside a JSON string almost the whole vocabulary (~247k tokens) is allowed. transformers'
PrefixConstrainedLogitsProcessor indexes the mask with that Python list and hands the enforcer the full prompt on
every step; together that cost ~100 ms per output token on the laptop (55 -> 8.4 tokens/s). JsonActionProcessor
computes the same mask with the same arithmetic but packs the list into a buffer first and passes only the
generated tokens (the enforcer starts from an empty state at its first call either way).
"""
from __future__ import annotations

from array import array
import math


ACTION_SCHEMA = {
    "anyOf": [
        {"type": "object", "properties": {"action": {"enum": ["finish"]}},
         "required": ["action"], "additionalProperties": False},
        {"type": "object", "properties": {
            "action": {"enum": ["call"]}, "name": {"type": "string", "minLength": 1},
            "arguments": {"type": "object"}},
         "required": ["action", "name", "arguments"], "additionalProperties": False},
    ]
}


class JsonActionDecoder:
    """Build the vocabulary tree once; create independent parser state per action."""

    def __init__(self, tokenizer, *, eos_token_id=None):
        from lmformatenforcer import TokenEnforcerTokenizerData
        special = set(tokenizer.all_special_ids)
        anchor = tokenizer.encode("0", add_special_tokens=False)[-1]
        regular = []
        for token_id in range(len(tokenizer)):
            if token_id in special:
                continue
            after_anchor = tokenizer.decode([anchor, token_id])[1:]
            single = tokenizer.decode([token_id])
            regular.append((token_id, after_anchor, len(after_anchor) > len(single)))

        def decode(tokens):
            return tokenizer.decode(tokens).rstrip("�")

        self.tokenizer_data = TokenEnforcerTokenizerData(
            regular, decode, tokenizer.eos_token_id if eos_token_id is None else eos_token_id,
            False, len(tokenizer))

    def new_logits_processor(self):
        """Per-generation processor; same scores as ``prefix_allowed_tokens_fn=new_prefix_function()``."""
        return JsonActionProcessor(self.tokenizer_data)

    def new_prefix_function(self):
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer
        enforcer = TokenEnforcer(self.tokenizer_data, JsonSchemaParser(ACTION_SCHEMA))

        def allowed_tokens(batch_id, input_ids):
            return enforcer.get_allowed_tokens(input_ids.tolist()).allowed_tokens

        return allowed_tokens


class JsonActionProcessor:
    """A transformers logits processor for batch size 1 that matches PrefixConstrainedLogitsProcessor exactly:
    -inf outside the allowed tokens, ``scores + mask`` inside, and the mask itself if nothing allowed is finite."""

    def __init__(self, tokenizer_data):
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer
        self.enforcer = TokenEnforcer(tokenizer_data, JsonSchemaParser(ACTION_SCHEMA))
        self.prompt_length = None

    def __call__(self, input_ids, scores):
        import torch
        if input_ids.shape[0] != 1:
            raise ValueError("the JSON action constraint supports batch size 1 only")
        if self.prompt_length is None:
            self.prompt_length = input_ids.shape[-1]
        allowed = self.enforcer.get_allowed_tokens(input_ids[0, self.prompt_length:].tolist()).allowed_tokens
        if len(allowed) == 0:
            raise ValueError("the JSON action constraint allows no token")
        index = torch.frombuffer(array("q", allowed), dtype=torch.int64).to(scores.device)
        mask = torch.full_like(scores, -math.inf)
        mask[0, index] = 0
        processed = scores + mask
        return torch.where(processed.amax(dim=-1, keepdim=True).isneginf(), mask, processed)
