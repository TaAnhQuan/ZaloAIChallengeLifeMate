"""Optional JSON action constraints; semantics remain with organizer validation.

Uses LM Format Enforcer's public low-level API. Its Transformers bridge imports
tokenization_utils, which is absent from our Transformers 5 runtime.
"""
from __future__ import annotations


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

    def new_prefix_function(self):
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer
        enforcer = TokenEnforcer(self.tokenizer_data, JsonSchemaParser(ACTION_SCHEMA))

        def allowed_tokens(batch_id, input_ids):
            return enforcer.get_allowed_tokens(input_ids.tolist()).allowed_tokens

        return allowed_tokens
