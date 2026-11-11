# ASR fine-tuning guide (PhoWhisper, LoRA)

Written November 7, 2026. Scope: fine-tune **only the ASR**. The LLM is not trained. Goal: lower WER on names, brands,
numbers and times, which is where the validation errors are (see `docs/ASR_ERROR_COMPARISON.md`).

Baselines to beat (frozen 200-case validation split, 651 clips): PhoWhisper-small 34.93% WER; PhoWhisper-medium
**29.33%** WER (requests 30.45%, history 28.24%).

Scripts are in `training_code/asr_finetune/`. `prepare_data.py` and `eval_wer.py` were run on this data. `train_lora.py` was
smoke-tested for 8 steps on PhoWhisper-medium (batch 2): it trained, merged the adapter, and the merged folder loaded and
transcribed through the project's ASR library. A full run has not been done. Measured speed in that smoke test was about
1.1 clips per second on the RTX 3060, so medium needs roughly an hour per epoch (3,884 clips) and small about a third of
that (rough estimates).

## 0. Decisions

| Question | Answer |
|---|---|
| Medium or small? | **Medium** fits on the RTX 3060 12 GB with LoRA, fp16 and gradient checkpointing (estimate, not measured). If it runs out of memory even with `--batch-size 2`, switch to small. |
| LoRA or full fine-tuning? | **LoRA.** Full fine-tuning of medium (769M parameters plus optimizer state) does not fit in 12 GB. LoRA trains about 1–2% of the weights. |
| Which data? | Only the frozen **training pool** (1,310 samples). The 200 validation samples and 35 reserved development samples are never used. The public test is never used. |
| Labels | Gold `audio_text` of each clip. No tool calls or other labels are used. |

## 1. Rules to keep

- Validation clips are used **once at the end** to measure WER. Do not tune hyperparameters on them. A 100-sample hold-out
  from the pool is used for monitoring (loss per epoch).
- No public-test audio or text in training (also no pseudo-labelling of it).
- Fixed seed (0), recorded run settings (`run.json`), base model revision recorded.
- Training data is organizer data under `data/`: do not copy it out of the machine. Only the merged model leaves.
- Keep raw ASR outputs unchanged after training; any text clean-up belongs in the agent, not in the transcript files.
- The competition requires inference offline with total parameters under 6B. Medium (0.76B) plus Qwen3.5-4B (4.66B) is
  about 5.42B. LoRA merged back into the model adds no parameters.
- The Docker guide asks for a `training_code/README`; this folder is the start of it. Check the competition rules on
  fine-tuning and eligible data before the final upload.

## 2. Quick path: PhoWhisper-small with the project `.venv`

Everything runs in the project's own `.venv` (Python 3.12, torch 2.7.1+cu128, transformers 4.57.1). No `.runtime` venv is
needed. The model cache stays in the project at `.runtime\huggingface` (the `HF_HOME` default; set `HF_HOME` to use
another folder). One helper script runs each stage, from the repo root:

```powershell
.\training_code\asr_finetune\run_small.ps1 -Stage install     # peft + accelerate into .venv; re-pins transformers 4.57.1
.\training_code\asr_finetune\run_small.ps1 -Stage download    # PhoWhisper-small via hf-mirror.com, falls back to huggingface.co
.\training_code\asr_finetune\run_small.ps1 -Stage data        # only if .runtime\asr-finetune\data is missing
.\training_code\asr_finetune\run_small.ps1 -Stage baseline    # hold-out WER of the untouched small model
.\training_code\asr_finetune\run_small.ps1 -Stage train       # LoRA training, output .runtime\asr-finetune\small-run1
.\training_code\asr_finetune\run_small.ps1 -Stage eval        # hold-out WER of the merged model
.\training_code\asr_finetune\run_small.ps1 -Stage validate    # the one-time 651-clip validation check
```

If PowerShell blocks the script: `powershell -ExecutionPolicy Bypass -File .\training_code\asr_finetune\run_small.ps1 -Stage ...`.
Options: `-Run small-run2` (a new output name for each run), `-BatchSize 8 -GradAccum 2 -Lr 5e-4 -Epochs 3`.

Notes:

- `download` tries the mirror first (`download_model.py`). The mirror currently redirects to huggingface.co and
  `huggingface_hub` can fail on that, so the script then retries on huggingface.co by itself. Only this stage is online.
- `baseline` and `train` use the pinned revision `a86b604c346caf7148c37512eafe783a16420adb`. `config.py` is not read for
  the model, so it can stay on medium.
- Baselines on the validation split: PhoWhisper-small **34.93%** (older recorded run; recomputed 3,301/9,449 edits),
  PhoWhisper-medium 29.33%. A tuned small model needs to beat 34.93% clearly to be useful and 29.33% to beat untuned medium.
- Out of memory: `-BatchSize 4 -GradAccum 4`, then `-BatchSize 2 -GradAccum 8`.

The manual commands behind each stage are in sections 3–7 (use `.\.venv\Scripts\python.exe` as `$py`).

## 3. Environment: the project `.venv`

The only packages added to `.venv` are `peft` and `accelerate` (the `install` stage). After it, `transformers` must still
read 4.57.1 and `torch` 2.7.1+cu128:

```powershell
.\.venv\Scripts\python.exe -m pip list | Select-String "^(torch|transformers|peft|accelerate|huggingface)"
```

`.runtime\asr-venv` and `.runtime\agent-venv` are untouched. Keep `.runtime\venv-freeze.txt` (written by `install`): it is
part of the training record.

Environment variables for the manual commands below (the script sets these for you):

```powershell
$env:PYTHONUTF8="1"; $env:HF_HOME="$PWD\.runtime\huggingface"; $env:HF_HUB_OFFLINE="1"
$py = ".\.venv\Scripts\python.exe"
```

## 4. Step 1: build the data manifests

```powershell
& $py training_code\asr_finetune\prepare_data.py
```

Expected output (already checked on this machine):

```
train        1210 samples  3884 clips
holdout       100 samples   361 clips
validation    200 samples   651 clips
```

Files go to `.runtime\asr-finetune\data\`. The script stops if validation audio is identical to any training audio.
To use a new hold-out, pass a new `--out-dir` and `--seed`.

## 5. Step 2: baseline WER with the model you start from

```powershell
$base = (Get-ChildItem .\.runtime\huggingface\hub\models--vinai--PhoWhisper-medium\snapshots).FullName
& $py training_code\asr_finetune\eval_wer.py --model $base `
  --manifest .runtime\asr-finetune\data\holdout.jsonl --output reports\asr-ft-baseline-holdout.md
```

Note the hold-out WER. Do not run the validation set yet (or only to confirm the 29.33% baseline once). The script uses the
project's ASR library and batches like the live path, so the numbers match `codes.evaluation.recognition` (checked: 41.31%
on both for the first 10 validation samples).

## 6. Step 3: train

```powershell
& $py training_code\asr_finetune\train_lora.py --output-dir .runtime\asr-finetune\run1
```

Defaults: LoRA rank 32 on all attention and feed-forward projections, learning rate 3e-4, 3 epochs, batch 4 with
gradient accumulation 4 (effective batch 16), fp16, seed 0. About 3,884 clips make roughly 240 steps per epoch.
Time per epoch is an estimate, not measured: allow tens of minutes on the RTX 3060.

What to watch in the log (every 25 steps) and at each epoch:

- `loss` should fall steadily; `eval_loss` (hold-out) should fall and then flatten. If `eval_loss` rises while `loss` keeps
  falling, it is overfitting to the repeated sentence templates: use fewer epochs (`--epochs 2`) or a lower rank.
- Out of memory: `--batch-size 2 --grad-accum 8`. Still failing: `--batch-size 1 --grad-accum 16`, or switch to small.
- Loss `nan` with fp16: lower the learning rate (`--lr 1e-4`).
- Dataloader worker errors on Windows: `--workers 0`.
- `load_best_model_at_end` problems with adapters: remove that option in the script and use the last epoch.

The result is `.runtime\asr-finetune\run1\merged` (fp16 model folder, about 1.5 GB) and `run.json` (settings, log).
Use a new `--output-dir` for every run; the script refuses an existing one.

## 7. Step 4: evaluate the merged model

```powershell
$ft = ".\.runtime\asr-finetune\run1\merged"
& $py training_code\asr_finetune\eval_wer.py --model $ft `
  --manifest .runtime\asr-finetune\data\holdout.jsonl --output reports\asr-ft-run1-holdout.md
# only when the hold-out result is good: the one-time validation check
& $py training_code\asr_finetune\eval_wer.py --model $ft `
  --manifest .runtime\asr-finetune\data\validation.jsonl --output reports\asr-ft-run1-validation.md
```

Compare with 29.33% (medium baseline, validation) and look at the "worst 30" table: names, brands and numbers should
improve. Adopt the model only if **validation WER is clearly lower** and the worst cases are not worse than before.

Output style will change: the model learns the gold text style (capitalisation, punctuation, digits for some numbers
and words for others). The WER metric lowercases and strips punctuation, but digit-versus-word differences still count.
Check a few transcripts by eye. The agent needs to cope with the new style, which is why the full agent score should be
re-measured (Step 6).

## 8. Step 5: iterate (only if time allows)

Change one thing per run, with a new output folder: epochs, rank, learning rate, or adding the small model. Never pick
settings by looking at the validation WER repeatedly; choose on the hold-out and confirm once on validation.

Run 1 (small, LoRA r32, 3 epochs, lr 5e-4): hold-out 12.74%, validation 14.03%. Options added afterwards, all untested
for accuracy (each mode was smoke-tested for a few steps only; no gain has been measured):

| Run | Command (from the repo root) |
|---|---|
| Augmentation | `.\training_code\asr_finetune\run_small.ps1 -Stage train -Run small-aug -Augment -SpecAugment` |
| Longer | `... -Stage train -Run small-ep6 -Epochs 6` |
| Full fine-tune | `... -Stage train -Run small-full -Full -BatchSize 4 -GradAccum 4` (lr defaults to 1e-5; about 6–7 GB GPU in the smoke test) |
| Best combination | `... -Stage train -Run small-full-aug -Full -Augment -SpecAugment -BatchSize 4 -GradAccum 4 -Epochs 5` |
| Final model | the same settings plus `-AddHoldout`, only after the settings are chosen |

Evaluate each on the hold-out (`-Stage eval -Run <name>`). Decoding experiments need no training:
`-Stage eval -Run small-run1 -Beams 5` and `-Beams 5 -NoRepeatNgram 4` (reports get a suffix such as `-beams5`). Beam search
is applied only inside `eval_wer.py`. To use it in the pipeline `num_beams` in `codes/zaic_asr/model.py` has to change, which
changes the ASR code hash that the agent's provenance checks. Run `-Stage validate` once, for the final candidate.

## 9. Step 6: plug it into the pipeline (not done yet)

The ASR library can already load a local folder (`ASR(model_id=<folder>)`), but the agent's recognition checks
(`codes/agent/recognition.py`, `codes/agent/asr_worker.py`) require the pinned hub model and revision. To use the fine-tuned
model they need a small change: accept a local folder identified by a hash of its files, and record it in the manifest.
Then re-run, with new output folders, the validation ASR, the agent and the report (commands in
`docs/ARCHITECTURE_REPORT.md`, section 7) and compare against 16.96 / 17.53 (Ollama `qwen3.5:4b`) before adopting it.
Docker must include the `merged` folder, so it also has to be packaged offline. Ask for this change once a merged model
beats the baseline on validation WER.

## 10. Checklist

- [ ] `.venv` has peft + accelerate (`-Stage install`); `venv-freeze.txt` kept
- [ ] `prepare_data.py` run; counts match
- [ ] Baseline hold-out WER recorded
- [ ] `train_lora.py` run; `run.json` kept; eval loss looks sane
- [ ] Hold-out WER improved; validation WER checked once
- [ ] Worst-clip table inspected (names, brands, numbers)
- [ ] Decision recorded: adopt or not
- [ ] If adopted: pipeline change, agent re-run, Docker packaging
