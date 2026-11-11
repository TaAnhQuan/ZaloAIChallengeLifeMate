# saved_models

Inference weights for the Docker image. The weights themselves are git-ignored (too large); only this README, the `.gitkeep` files and `asr/model_manifest.json` are tracked.

- `asr/` - **small-run1**: PhoWhisper-small (`vinai/PhoWhisper-small` @ `a86b604c...`) with the LoRA merged, fp16 safetensors, 241,734,912 parameters, decoded with beam 5. Weights sha256 `dde11b611631f654339d09b013309c70f0c62c9074c385915671e22da8675c3f`. Every file is listed with its sha256 in `asr/model_manifest.json`; `infer.py` / `docker_predict` refuse the folder if anything differs (`codes/agent/asr_model_manifest.py`).
- `hf/` - the pinned Qwen3.5-4B snapshot in Hugging Face cache layout (`hf/hub/models--Qwen--Qwen3.5-4B/...`), copied from `.runtime/huggingface` before the final build (about 8 GB, not present in a fresh clone).

Restore the ASR folder in a fresh clone from `.runtime/asr-finetune/small-run1/merged` (see `training_code/README.md` to retrain) and run
`python -m training_code.asr_round2.make_model_manifest --model-dir saved_models/asr --expect-weights-sha256 dde11b61...5c3f`
only if `model_manifest.json` is missing; the tracked manifest must match byte for byte.
