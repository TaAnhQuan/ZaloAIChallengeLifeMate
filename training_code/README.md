# training_code: LifeMate (Zalo AI Challenge 2026)

Only the ASR model is trained. The LLM (Qwen3.5-4B) is used as released, with a fixed prompt and tool-calling loop.

## Solution in short

```
raw WAV (request + earlier user turns)
   -> ASR: PhoWhisper-small, LoRA fine-tuned on the organizer's training split, merged, beam search 5   (codes/zaic_asr, codes/agent/asr_server.py)
   -> agent: Qwen3.5-4B (4.66B parameters, NF4, context limit 16,384 tokens), constrained JSON actions,
      reference-grounding guards, 5 fixed demonstrations from the training split, <= 8 tool calls  (codes/agent)
   -> organizer ToolEnv (one per sample): tool_calls and state_hash are read from the environment, never produced by the model
```

| Component | Model | Parameters | Source (public, released before 2026-10-26) |
|---|---|---:|---|
| ASR (fine-tuned) | PhoWhisper-small + LoRA, merged | 241,734,912 | base https://huggingface.co/vinai/PhoWhisper-small @ `a86b604c346caf7148c37512eafe783a16420adb` |
| LLM (not trained) | Qwen3.5-4B | 4,659,865,088 | https://huggingface.co/Qwen/Qwen3.5-4B @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

Total 4.902B parameters (limit 6B, LLM under 5B). The base PhoWhisper model is NOT in the Docker image; only the tuned folder is.
The tuned ASR folder is described by `model_manifest.json` (sha256 of every file, parameter count, base revision) and is verified on every load.

## Data

Only the organizer's training split (`data/train`, 1,545 labelled samples). No external speech data, no synthetic data, no public-test audio or labels.
The split used for development is frozen in `splits/` (1,310 training pool / 200 validation / 35 reserved). The **shipped model, small-run1**, is trained on
1,210 pool samples; the other 100 pool samples were a hold-out used to choose the epoch. Validation and the reserved ids are never trained on.
A later retrain on pool + hold-out (`final-run1`) had lower validation WER but a lower end-to-end score (27.65 vs 28.51), so it was not adopted
(`docs/asr_round2/phase-G.md`). The audio of the organizer
data cannot be re-published, so reproduction needs the organizer package (`data/`).

## Reproduce the ASR training (Windows PowerShell shown; same commands work on Linux with python)

```powershell
python -m venv .venv ; .\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers==4.57.1 huggingface_hub==0.36.2 numpy scipy peft==0.21.2 accelerate==1.15.0
.\training_code\asr_finetune\run_small.ps1 -Stage download          # PhoWhisper-small at the pinned revision
.\training_code\asr_finetune\run_small.ps1 -Stage data              # manifests + leakage check (ids and audio sha256)
# round 1 recipe (the model behind the 28.51 validation score)
.\training_code\asr_finetune\run_small.ps1 -Stage train -Run small-run1
# optional (not shipped): same recipe, fixed 3 epochs, training pool + the 100 held-out samples, deterministic algorithms, seed 0
.\.venv\Scripts\python.exe -m training_code.asr_round2.train_fixed --train-manifest .runtime\asr-finetune\data\train.jsonl `
    .runtime\asr-finetune\data\holdout.jsonl --allow-holdout --deterministic --output-dir .runtime\asr-finetune\round2\final-run1
```

Recipe: LoRA rank 32, alpha 64, dropout 0.05 on `q_proj k_proj v_proj out_proj fc1 fc2`; learning rate 5e-4 (linear decay, 100 warm-up steps);
3 epochs; per-device batch 8 x gradient accumulation 2; fp16 autocast; gradient checkpointing; seed 0; labels = gold transcripts as written.
Training takes about 32 minutes on one RTX 3060 (12 GB). The LoRA adapter is merged into the base weights and saved as fp16 safetensors.

## Files

- `asr_finetune/`: round-1 scripts (data manifests, LoRA training, WER evaluation, error breakdown, `run_small.ps1`)
- `asr_round2/`: split guard (no overlap with validation, hold-out or reserved ids, by id and audio hash), fixed-recipe trainer `train_fixed.py`,
  cross-fit folds, decoding with beams, metrics and reports, `run_round2.ps1`
- shipped weights and their sha256 manifest: `saved_models/asr/` (see `saved_models/README.md`)
- reports and plans: `docs/asr_round2/` (tracked copies of the round-2 reports), `plans/asr/`; the ASR evaluation report: `docs/ASR_FINETUNE_REPORT.md`

## Inference (offline)

`docker/predict.py` (entry used by `predict.sh`): persistent ASR process, then for every sample ASR -> agent -> `env.get_tool_calls()` / `env.get_state_hash()`,
writing `/result/submission.jsonl` with the per-sample `time` in milliseconds. Seeds are fixed (42 in the notebook and `predict.py`; 0 for training and decoding).
