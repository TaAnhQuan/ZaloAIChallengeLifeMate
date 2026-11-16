"""Local greedy Transformers backend for the paired Qwen development benchmark."""
from __future__ import annotations

import copy
import os
from importlib.metadata import version
from pathlib import Path
import time


MODELS = {
    "qwen3": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "qwen3.5": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
# nf4: 4-bit NormalFloat weights with bf16 compute (fits the 8 GB development laptop).
# bf16: unquantized bf16 weights (~9 GB; needs a >= 16 GB GPU). Decision D4 in plans/agent/OPEN_WORK_DIVISION.md.
PRECISIONS = ("nf4", "bf16")


class TransformersBackend:
    is_production = True

    def __init__(self, model: str, *, offline: bool = True, context_limit: int = 16384,
                 constrain_json: bool = False, audit: bool = False, kernel_profile=None,
                 precision: str = "nf4", kernel_warmup: bool = False, prefix_cache: bool = False):
        if model not in MODELS:
            raise ValueError("unsupported benchmark model")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if kernel_warmup and kernel_profile is not None:
            raise ValueError("use either a saved kernel profile or the kernel warm-up, not both")
        if prefix_cache and audit:
            raise ValueError("the prefix cache cannot be combined with the audit hooks")
        if not 256 < context_limit <= 16384:
            raise ValueError("context limit must be between 257 and 16384")
        os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".runtime/huggingface"))
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
        # Without this, the caching allocator fragments as prompt lengths vary: on the 8 GB laptop
        # reserved memory reached the card's limit at ~8.6k tokens and prefill slowed 4-7x
        # (plans/archive/agent/ONE_DAY_FIXES.md). Allocation only; kernel arithmetic is unchanged.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
        self.audit = audit
        self.prefix_cache = prefix_cache
        self._prefix = None             # (token ids, cache) of the current sample's initial messages
        self._prefix_n = None           # number of initial messages, set by begin_sample()
        self.prefix_stats = {"built": 0, "reused": 0, "fallback": 0}
        self.device = "cuda:0"
        self.kernel_profile = None
        started = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision,
                                                       local_files_only=offline)
        model_class = AutoModelForCausalLM
        if model == "qwen3.5":
            from transformers import Qwen3_5ForCausalLM
            model_class = Qwen3_5ForCausalLM
        self.precision = precision
        quantization = {}
        if precision == "nf4":
            quantization["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        print(f"Loading {self.model_id}: {'NF4 / BF16 compute' if precision == 'nf4' else 'BF16 weights'}", flush=True)
        self.model, loading_info = model_class.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=offline,
            dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", output_loading_info=True,
            **quantization,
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
                           "gpu": torch.cuda.get_device_name(), "precision": precision,
                           "quantization": "NF4 double-quant" if precision == "nf4" else "none",
                           "compute_dtype": "bfloat16", "seed": 0, "do_sample": False,
                           "sdpa_backend": ("FLASH_ATTENTION only" if self.sdpa_policy == "flash" else
                                            "FLASH_ATTENTION > EFFICIENT_ATTENTION > MATH (first available)"),
                           "disable_compile": True,
                           "enable_thinking": False, "context_limit": context_limit,
                           "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                           "constrain_json": constrain_json, "prefix_cache": prefix_cache,
                           "model_eos_token_id": self.model.generation_config.eos_token_id,
                           "tokenizer_eos_token_id": self.tokenizer.eos_token_id,
                           "lm_format_enforcer": version("lm-format-enforcer") if constrain_json else None,
                           "load_seconds": self.load_seconds,
                           "bitsandbytes": version("bitsandbytes"), "accelerate": version("accelerate"),
                           "huggingface_hub": version("huggingface-hub"), "tokenizers": version("tokenizers"),
                           "stored_tensor_elements_after_quantization": sum(p.numel() for p in self.model.parameters()),
                           "unexpected_weight_keys": len(loading_info.get("unexpected_keys", [])),
                           "missing_weight_keys": len(loading_info.get("missing_keys", []))}
        if audit or kernel_profile is not None:
            from .backend_audit import digest_json, runtime_flags, state_digest
            print("Auditing loaded state" + (", including NF4 quantization metadata" if precision == "nf4" else ""), flush=True)
            self.provenance["audit"] = {"runtime": runtime_flags(torch),
                "model_config_sha256": digest_json(self.model.config.to_dict()),
                "generation_config_sha256": digest_json(self.model.generation_config.to_dict()),
                "state": state_digest(self.model.state_dict(), torch)}
        if kernel_profile is not None:
            from .kernel_profile import apply
            self.kernel_profile = apply(kernel_profile, self.provenance)
            self.provenance["kernel_profile"] = self.kernel_profile
            if not audit:
                # Hash weights once at startup; per-tensor diagnostics stay opt-in.
                self.provenance["audit"]["state"].pop("tensors")
        self.kernel_warmup = kernel_warmup
        if kernel_warmup:
            from .kernel_profile import pin_from_warmup
            print("Warming up and pinning the linear-attention kernels for this GPU", flush=True)
            self.kernel_profile = pin_from_warmup(self)
            self.provenance["kernel_profile"] = self.kernel_profile

    def _sync(self) -> None:
        self.torch.cuda.synchronize()

    def begin_sample(self, n_initial_messages: int) -> None:
        """Start a new conversation: the first `n_initial_messages` are fixed, later turns only append.

        Drops any cache from the previous sample. A no-op unless the prefix cache is on.
        """
        self._prefix = None
        self._prefix_n = n_initial_messages if self.prefix_cache else None

    def _prefix_cache_for(self, messages, full_ids, allowed):
        """Cache of the initial messages for this sample, or (None, 0, 0.0) to use the ordinary path.

        The prefix is rendered without the generation prompt and must be an exact token prefix of the full prompt.
        Any doubt falls back to the uncached path, which is the unchanged behaviour.
        """
        torch = self.torch
        n = self._prefix_n
        if n is None or not 0 < n <= len(messages):
            return None, 0, 0.0
        text = self.tokenizer.apply_chat_template(messages[:n], tokenize=False,
                                                  add_generation_prompt=False, enable_thinking=False)
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        m = ids.shape[-1]
        if m >= full_ids.shape[-1] or not torch.equal(ids[0], full_ids[0, :m].cpu()):
            self.prefix_stats["fallback"] += 1
            return None, 0, 0.0
        key = tuple(ids[0].tolist())
        seconds = 0.0
        try:
            if self._prefix is None or self._prefix[0] != key:
                from torch.nn.attention import sdpa_kernel
                started = time.monotonic()
                with torch.inference_mode(), sdpa_kernel(allowed):
                    out = self.model(input_ids=ids.to(self.device), use_cache=True, logits_to_keep=1)
                self._sync()
                self._prefix = (key, out.past_key_values)
                seconds = time.monotonic() - started
                self.prefix_stats["built"] += 1
            else:
                self.prefix_stats["reused"] += 1
            cache = copy.deepcopy(self._prefix[1])
        except Exception:
            self._prefix = None
            self.prefix_stats["fallback"] += 1
            return None, 0, 0.0
        return cache, m, seconds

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
        audit_record = {}
        if self.audit:
            import hashlib
            from .backend_audit import kernel_state, state_digest, tensor_digest
            audit_record = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                            "inputs": state_digest(encoded, torch), "kernels_before": kernel_state()}
        input_tokens = encoded["input_ids"].shape[-1]
        if input_tokens + max_new_tokens > self.context_limit:
            raise ValueError(f"context overflow: {input_tokens}+{max_new_tokens}>{self.context_limit}")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        generation_options = {}
        if self.json_decoder is not None:
            from transformers import LogitsProcessorList
            generation_options["logits_processor"] = LogitsProcessorList([self.json_decoder.new_logits_processor()])
        allowed = ([SDPBackend.FLASH_ATTENTION] if self.sdpa_policy == "flash"
                   else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
        cache, cached_tokens, prefix_seconds = (self._prefix_cache_for(messages, encoded["input_ids"], allowed)
                                                if self.prefix_cache else (None, 0, 0.0))
        if cache is not None:
            generation_options["past_key_values"] = cache
            # A short query over a longer cached key needs an explicit attention mask, which FlashAttention does not
            # accept; the memory-efficient kernel does (decode steps and the memory bound are unchanged).
            if SDPBackend.EFFICIENT_ATTENTION not in allowed:
                allowed = allowed + [SDPBackend.EFFICIENT_ATTENTION]
        # Force a memory-efficient kernel rather than silently entering the
        # quadratic-memory math path on this 8 GB GPU. Unsupported devices fail
        # explicitly; all models in a comparison must use the same policy.
        hook = None
        if self.audit:
            def first_forward(module, args, result):
                if "prefill" not in audit_record:
                    audit_record["prefill"] = {"last_logits": tensor_digest(result.logits[:, -1, :], torch),
                                               "kernels": kernel_state()}
            hook = self.model.register_forward_hook(first_forward)
        # ZAC_SDPA_POLICY=flash (default, unchanged): FlashAttention only, fails explicitly where it is missing.
        # ZAC_SDPA_POLICY=auto: FlashAttention when the build and GPU have it, else memory-efficient, else math (deterministic
        # priority order). Needed on Windows builds of PyTorch (no flash kernels) and as a safety net on untested GPUs.
        try:
            with torch.inference_mode(), sdpa_kernel(allowed):
                generated = self.model.generate(
                    **encoded, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                    use_cache=True, disable_compile=True, pad_token_id=self.tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([Deadline()]),
                    **generation_options,
                )
        finally:
            if hook is not None:
                hook.remove()
        self._sync()
        if self.kernel_profile is not None and self.kernel_warmup:
            # A kernel the warm-up missed has just tuned once; pin it so it does not re-tune for other shapes.
            from .kernel_profile import pin_tuned
            self.kernel_profile["late_pinned"].extend(pin_tuned())
        elif self.kernel_profile is not None:
            from .kernel_profile import check_coverage
            check_coverage(self.kernel_profile["kernels"])
        tokens = generated[0, input_tokens:]
        output = self.tokenizer.decode(tokens, skip_special_tokens=True)
        record = {"input_tokens": input_tokens, "output_tokens": len(tokens),
                  "seconds": time.monotonic() - started,
                  "deadline_reached": time.monotonic() >= deadline}
        if self.prefix_cache:
            record["prefix_cached_tokens"] = cached_tokens
            record["prefix_build_seconds"] = prefix_seconds
        if self.audit:
            record["audit"] = {**audit_record, "output_ids": tensor_digest(tokens, torch),
                               "kernels_after": kernel_state()}
        self.generations.append(record)
        if len(tokens) >= max_new_tokens:
            record["truncated_output"] = output
            record["truncated_token_ids"] = tokens.tolist()
            # Never execute syntactically valid output that was cut before EOS.
            raise RuntimeError("generation token limit reached; action not executed")
        return output
