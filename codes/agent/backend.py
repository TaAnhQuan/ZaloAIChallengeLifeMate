"""Local greedy Transformers backend for the paired Qwen development benchmark."""
from __future__ import annotations

import os
from importlib.metadata import version
from pathlib import Path
import time


MODELS = {
    "qwen3": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "qwen3.5": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}


class TransformersBackend:
    is_production = True

    def __init__(self, model: str, *, offline: bool = True, context_limit: int = 16384,
                 constrain_json: bool = False):
        if model not in MODELS:
            raise ValueError("unsupported benchmark model")
        if not 256 < context_limit <= 16384:
            raise ValueError("context limit must be between 257 and 16384")
        os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".runtime/huggingface"))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("benchmark requires a CUDA GPU")
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(8)
        self.sdpa_policy = os.environ.get("ZAC_SDPA_POLICY", "flash")
        if self.sdpa_policy not in ("flash", "auto"):
            raise ValueError("ZAC_SDPA_POLICY must be 'flash' or 'auto'")
        self.torch, self.transformers = torch, transformers
        self.model_id, self.revision = MODELS[model]
        self.context_limit = context_limit
        self.generations = []
        started = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision,
                                                       local_files_only=offline)
        model_class = AutoModelForCausalLM
        if model == "qwen3.5":
            from transformers import Qwen3_5ForCausalLM
            model_class = Qwen3_5ForCausalLM
        print(f"Loading {self.model_id}: NF4 / BF16 compute", flush=True)
        self.model, loading_info = model_class.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=offline,
            dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", output_loading_info=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_use_double_quant=True,
                                                  bnb_4bit_compute_dtype=torch.bfloat16),
        )
        if loading_info.get("missing_keys") or loading_info.get("mismatched_keys"):
            raise RuntimeError(f"incomplete pretrained weights: {loading_info}")
        self.model.eval()
        self.json_decoder = None
        if constrain_json:
            from .constraints import JsonActionDecoder
            print("Preparing JSON action decoder", flush=True)
            self.json_decoder = JsonActionDecoder(
                self.tokenizer, eos_token_id=self.model.generation_config.eos_token_id)
        torch.cuda.synchronize()
        self.load_seconds = time.monotonic() - started
        self.provenance = {"model_id": self.model_id, "revision": self.revision,
                           "transformers": transformers.__version__, "torch": torch.__version__,
                           "gpu": torch.cuda.get_device_name(), "quantization": "NF4 double-quant",
                           "compute_dtype": "bfloat16", "seed": 0, "do_sample": False,
                           "sdpa_backend": ("FLASH_ATTENTION only" if self.sdpa_policy == "flash" else
                                            "FLASH_ATTENTION > EFFICIENT_ATTENTION > MATH (first available)"),
                           "disable_compile": True,
                           "enable_thinking": False, "context_limit": context_limit,
                           "constrain_json": constrain_json,
                           "model_eos_token_id": self.model.generation_config.eos_token_id,
                           "tokenizer_eos_token_id": self.tokenizer.eos_token_id,
                           "lm_format_enforcer": version("lm-format-enforcer") if constrain_json else None,
                           "load_seconds": self.load_seconds,
                           "bitsandbytes": version("bitsandbytes"), "accelerate": version("accelerate"),
                           "huggingface_hub": version("huggingface-hub"), "tokenizers": version("tokenizers"),
                           "stored_tensor_elements_after_quantization": sum(p.numel() for p in self.model.parameters()),
                           "unexpected_weight_keys": len(loading_info.get("unexpected_keys", [])),
                           "missing_weight_keys": len(loading_info.get("missing_keys", []))}

    def generate(self, messages, *, max_new_tokens: int, deadline: float) -> str:
        from transformers import StoppingCriteria, StoppingCriteriaList
        from torch.nn.attention import sdpa_kernel, SDPBackend
        torch = self.torch

        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return time.monotonic() >= deadline

        if time.monotonic() >= deadline:
            raise TimeoutError("generation deadline exhausted")
        started = time.monotonic()
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_tokens = encoded["input_ids"].shape[-1]
        if input_tokens + max_new_tokens > self.context_limit:
            raise ValueError(f"context overflow: {input_tokens}+{max_new_tokens}>{self.context_limit}")
        encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
        generation_options = {}
        if self.json_decoder is not None:
            generation_options["prefix_allowed_tokens_fn"] = self.json_decoder.new_prefix_function()
        # Force a memory-efficient kernel rather than silently entering the
        # quadratic-memory math path on this 8 GB GPU. Unsupported devices fail
        # explicitly; all models in a comparison must use the same policy.
        # ZAC_SDPA_POLICY=flash (default, unchanged): FlashAttention only, fails explicitly where it is missing.
        # ZAC_SDPA_POLICY=auto: FlashAttention when the build and GPU have it, else memory-efficient, else math (deterministic
        # priority order). Needed on Windows builds of PyTorch (no flash kernels) and as a safety net on untested GPUs.
        allowed = ([SDPBackend.FLASH_ATTENTION] if self.sdpa_policy == "flash"
                   else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
        with torch.inference_mode(), sdpa_kernel(allowed):
            generated = self.model.generate(
                **encoded, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                use_cache=True, disable_compile=True, pad_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([Deadline()]),
                **generation_options,
            )
        torch.cuda.synchronize()
        tokens = generated[0, input_tokens:]
        output = self.tokenizer.decode(tokens, skip_special_tokens=True)
        record = {"input_tokens": input_tokens, "output_tokens": len(tokens),
                  "seconds": time.monotonic() - started,
                  "deadline_reached": time.monotonic() >= deadline}
        self.generations.append(record)
        if len(tokens) >= max_new_tokens:
            record["truncated_output"] = output
            record["truncated_token_ids"] = tokens.tolist()
            # Never execute syntactically valid output that was cut before EOS.
            raise RuntimeError("generation token limit reached; action not executed")
        return output
