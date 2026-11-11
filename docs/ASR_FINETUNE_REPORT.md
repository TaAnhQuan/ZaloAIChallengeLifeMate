# ASR fine-tuning report: PhoWhisper-small for the LifeMate voice assistant

Date 2026-11-09. Scope: the speech-recognition component only (the LLM agent is not trained). This report states what was
done, what was measured, how much each number can be trusted, and what an independent reviewer should check. Every number
comes from a file listed in section 10; nothing here was copied from memory.

## 1. Summary

| | |
|---|---|
| Task | Transcribe Vietnamese spoken requests to a voice assistant (the final request plus earlier user turns) so an LLM agent can call tools |
| Model | `vinai/PhoWhisper-small` (Whisper-small architecture, 241.7M parameters), fine-tuned with LoRA on 5.3 hours of the organizer's training audio, adapter merged back into the weights |
| Main result | Word error rate on a held-out validation split of 200 samples (651 clips, 0.9 h): **34.93% -> 13.20%** (62% fewer errors), 95% interval for the tuned model 11.96-14.58% |
| Context | Pretrained PhoWhisper-medium (3x larger): 29.33%. OpenAI Whisper-small: 59.78% |
| Downstream effect | Local end-to-end score of the full agent (200 validation cases): **16.96 -> 28.51** with the same LLM and settings; paired difference +11.55 points, 95% interval +6.29 to +16.80 |
| Cost | 32 minutes of training on one RTX 3060 (12 GB); ASR time per sample mean 2.2 s, max 5.8 s |
| Budget | Total parameters with the 4.66B LLM: 4.902B (limit 6B) |

What is solid: the large improvement over the pretrained model, which is far outside the statistical noise. What is less
solid: the ranking among the tuned variants (differences of 0.3-0.5 WER points between runs are inside the noise of a single
seed and a 100-sample hold-out), and any claim about unseen test data (section 8). Remaining errors are mostly ordinary
Vietnamese words (dialect, fast speech, sound-alikes), not numbers; names and brand codes are the weakest slots.

## 2. Setting

LifeMate (Zalo AI Challenge 2026): input is audio plus context, history and installed tool schemas; output is a list of tool
calls. Pipeline: ASR -> LLM agent -> the organizer's tool environment. Scoring is a state-hash gate multiplied by a tool-call F1,
so wrong **names, numbers and times** matter more than filler words. Constraints that shape the ASR: total parameters under 6B
(the LLM, Qwen3.5-4B, uses 4.66B, so ASR must stay under 1.34B), offline inference, at most 30 s per sample, deterministic decoding, models
and data released before 2026-10-26.

## 3. Data

All data is the organizer's labelled training split (1,545 samples). Gold text is the human transcript `audio_text`. No external
speech data, no public-test audio, no pseudo-labels.

| Subset | Samples | Clips (request + history user turns) | Audio | Mean clip | Words |
|---|---:|---:|---:|---:|---:|
| Training | 1,210 | 3,884 (1,210 + 2,674) | 5.26 h | 4.9 s | 55,642 |
| Hold-out (monitoring, selection) | 100 | 361 (100 + 261) | 0.48 h | 4.8 s | 5,047 |
| Validation (final measurement) | 200 | 651 (200 + 451) | 0.90 h | 5.0 s | 9,446 |
| Reserved development ids (never used) | 35 | - | - | - | - |

How the splits were made: an audio-grouped, stratified, frozen partition (`splits/*.json`, algorithm
`audio-grouped-largest-remainder-v1`): 1,310 pool / 200 validation / 35 reserved; the hold-out is 100 pool samples drawn with seed 0.
Leakage controls: sample ids are disjoint, and the sha256 of every validation audio file is checked against all training
audio (round 1: `prepare_data.py` aborts on any match; round 2: `split_guard.py`, checked against the real manifests: it passes the
training manifest and rejects the holdout and validation manifests). Only user turns of the history are transcribed; assistant turns have no audio.

**Sentence overlap (is the model memorizing templates?).** Of 651 validation clips, 632 (97.1%) are sentences that do not
occur in the training text, even after masking numbers; their WER is 12.73%. The 13 clips with an exact duplicate in training
(2.0%) have 6.10% WER on only 82 words. Hold-out: 97.2% novel, 11.29%. The result is therefore not driven by repeated sentences.
Speaker identity is not provided and speaker overlap across splits was not analyzed.

## 4. Method

| Item | Setting |
|---|---|
| Base model | `vinai/PhoWhisper-small`, revision `a86b604c346caf7148c37512eafe783a16420adb` |
| Adaptation | LoRA rank 32, alpha 64, dropout 0.05, on `q_proj k_proj v_proj out_proj fc1 fc2` of the encoder and decoder; 12,976,128 trainable parameters (5.09% of 254.7M including the adapter) |
| Optimization | lr 5e-4, linear decay, 100 warmup steps, 3 epochs = 729 optimizer steps, per-device batch 8 x gradient accumulation 2 = effective 16, fp16 mixed precision, gradient checkpointing, seed 0; other Trainer defaults (AdamW, weight decay 0) |
| Targets | gold `audio_text` as written (digits and words mixed), language/task prefix tokens `vi` / `transcribe`, loss on text tokens |
| Model selection | best epoch by hold-out evaluation loss (epoch 3: 0.3833, 0.3165, **0.3042**) |
| Output | LoRA merged into the base, saved as fp16 safetensors: 241,734,912 parameters, 461 MB, sha256 `dde11b611631f654339d09b013309c70f0c62c9074c385915671e22da8675c3f` |
| Decoding | transformers pipeline, 30 s chunking, fp16, **beam search width 5**, no sampling, language `vi`, one batch per sample (`min(clips, 8)`), `configure_determinism(0)` |
| Hardware | RTX 3060 12 GB; Python 3.12.3, torch 2.7.1+cu128, transformers 4.57.1, peft 0.21.2, accelerate 1.15.0 |
| Training time | 1,907 s (31.8 min) |

Code: `training_code/asr_finetune/{prepare_data,train_lora,eval_wer,error_breakdown}.py`, driven by `run_small.ps1`. Word error rate
follows the project metric: NFC, lowercase, punctuation removed, whitespace tokens; digits versus spoken numbers count as errors
("raw WER"). Section 6 adds a second, normalized variant.

## 5. Results

### 5.1 Word error rate (raw WER, all clips)

| Model / decoding | Hold-out (361 clips) | Validation (651 clips) |
|---|---:|---:|
| OpenAI Whisper-small, pretrained | - | 59.78% (5,649/9,449) |
| PhoWhisper-medium, pretrained | - | 29.33% (2,771/9,449) |
| PhoWhisper-small, pretrained | 33.66% (1,699/5,048) | 34.93% (3,301/9,449) |
| **small-run1, greedy** | 12.74% (643) | 14.03% (1,326) |
| **small-run1, beams 5** (selected) | **11.91%** (601) | **13.20%** (1,247) |
| small-run1, beams 5, no-repeat-ngram 4 | 12.38% | - |
| small-aug (LoRA + speed/noise waveform augmentation + SpecAugment, 3 epochs), greedy | 13.03% | - |
| small-full-aug (all weights, lr 1e-5, 5 epochs, same augmentation), greedy | 13.19% | - |

Request versus history clips (small-run1, beams 5): hold-out 12.63% / 11.36%; validation 14.45% / 11.99%. Requests are longer (7.5 s vs 3.9 s) and
contain more slots, and are the clips the agent depends on most.

Uncertainty (sample-level bootstrap, 2,000 resamples, seed 0): validation raw WER 13.20% [11.96, 14.58], normalized 12.61% [11.35, 13.98];
hold-out raw 11.91% [10.05, 13.95], normalized 11.20% [9.46, 13.18].

Reading of the ablations: no variant beat plain LoRA on clean hold-out audio. The augmented and full-fine-tuning runs reached a **lower**
hold-out evaluation loss (small-aug 0.2789; small-full-aug best 0.2822 at epoch 4 of 5, then rising to 0.2892) yet a slightly **higher** WER,
so evaluation loss and WER disagreed and WER was used. Their gaps to run 1 (0.3 and 0.45 points) are smaller than the bootstrap interval, so they are
"not better", not "worse". Beam search lowered WER on both sets (-0.83 on each); forbidding repeated 4-grams hurt (+0.47).

### 5.2 Metrics that target the slots that decide the score (small-run1, beams 5)

Definitions are in the appendix. "Normalized" WER maps digits to spoken words and merges spelling variants (mốt/một, lăm/năm, tư/bốn, ngàn/nghìn).

| Set | Normalized WER | CER | Critical-token error | Name/text slots exact (fuzzy) | Number/time spans recovered |
|---|---:|---:|---:|---:|---:|
| Validation, requests (200) | 13.85% | 8.25% | 6.54% (28/428) | 73.0% (86.5%) of 74 | 87.9% of 199 |
| Validation, history (451) | 11.41% | 7.04% | 4.50% (15/333) | - | - |
| Validation, all (651) | 12.61% | 7.64% | 5.65% (43/761) | | |
| Hold-out, requests (100) | 11.68% | 6.68% | 5.19% (8/154) | 72.5% (85.0%) of 40 | 88.9% of 72 |
| Hold-out, all (361) | 11.20% | 6.52% | 5.66% (22/389) | | |

Findings: (a) normalization changes WER by only 0.6-0.7 points, because only about 6% of gold labels contain digits; (b) numbers and times are
recognized better than the average word (critical-token error 5.7% vs 12.6% WER); (c) names and free-text arguments are the weakest slots: 27% of the 74 validation
slots are not exactly right (contacts.search.query 82% exact on 22 slots, news.search.query 25% on 4, podcast_radio.search.query 0 of 2).
Slot counts are small, so these rates carry wide uncertainty.

Critical-token errors by class (hold-out + validation, 1,012 clips):

| Class | Tokens | Wrong | Rate |
|---|---:|---:|---:|
| digit words (không..chín) | 653 | 23 | 3.5% |
| clock words (giờ, phút, kém, rưỡi) | 182 | 12 | 6.6% |
| tens, hundreds, linh | 173 | 16 | 9.2% |
| weekday | 51 | 4 | 7.8% |
| scale and money (nghìn, triệu, tỷ, đồng) | 59 | 3 | 5.1% |
| digits left in text (brand/model codes: RON95, VTV3, RV221) | 32 | 7 | **21.9%** |

Caveat on the "tens" row: 5 of its 6 "mươi" deletions are not recognition errors. The model wrote what was said digit by digit ("hai sáu độ" for 26°,
"chín lăm" for xăng 95, "bốn hai phố" for 42) while the normalizer expects the cardinal reading ("hai mươi sáu"). The metric therefore overstates number errors slightly,
and, more importantly, **a rule that rewrites digits to cardinal words in training labels would sometimes contradict the audio** (relevant to the planned label v2).

### 5.3 Robustness (hold-out, 361 clips per condition, audio never seen in training)

| Condition | Normalized WER | Change | Critical-token error | Name/text slots exact | Number/time spans |
|---|---:|---:|---:|---:|---:|
| clean | 11.20% | - | 5.66% | 72.5% | 88.9% |
| noise 15 dB SNR | 14.43% | +3.23 | 6.94% | 70.0% | 88.9% |
| noise 10 dB SNR | 16.67% | +5.47 | 7.97% | 70.0% | 87.5% |
| **room reverb** (synthetic impulse response, RT60 0.25-0.5 s) | **20.39%** | **+9.19** | 8.23% | 65.0% | 83.3% |
| speed 0.9x | 12.10% | +0.91 | 5.14% | 67.5% | 90.3% |
| speed 1.1x | 11.97% | +0.77 | 5.91% | 65.0% | 90.3% |
| phone line (8 kHz + mu-law; mild, about 28 dB SNR) | 12.32% | +1.12 | 6.17% | 75.0% | 88.9% |
| mixed (one random condition per clip) | 14.62% | +3.42 | 6.94% | 65.0% | 88.9% |

The shifts are seeded and deterministic (checked: realized SNR 15.0 and 10.0 dB; speed changes lengths by 1.111x and 0.909x). The model was trained on clean
audio only. Reverb is the main weakness; whether the test audio contains reverb is unknown.

### 5.4 Headroom diagnostics

| Diagnostic | Result |
|---|---|
| N-best oracle (best of 5 beam candidates per clip) | Validation normalized WER 12.61% -> 9.64%; name slots exact 73.0% -> 78.4% (+4 of 74); number/time spans 87.9% -> 88.9%. Hold-out: 11.20% -> 8.95%, name slots unchanged. A perfect reranker would remove about 3 WER points; no reranker exists |
| Prompt coverage upper bound (allowed prompt sources only: profile, history text, tool arguments and results) | Only 14.9% of validation name slots (11 of 74) and 29.6% of number/time spans occur in any allowed source; requests without history: 1 of 34 slots. Contact lists exist only in forbidden state files. Prompt conditioning has a low ceiling |
| Time per sample (beam 5, 1-best) | Validation mean 2.22 s, p95 4.80 s, max 5.77 s; hold-out mean 2.24 s, max 6.39 s |

### 5.5 Effect on the full system

The tuned ASR was plugged into the real pipeline (`prepare_asr --asr-model-dir ... --asr-beams 5`, with the folder's file hashes verified on every load) and
run on the frozen 200-case validation split, with the agent LLM Ollama `qwen3.5:4b` (Q4_K_M, temperature 0, constrained JSON output, 5 fixed demonstrations, identical settings for all rows).
Score: local approximate scorer `lifemate-local-approx-v1` (state-hash gate x call F1); an empty answer scores 7.5.

| ASR in front of the agent | Local score /100 | State matches (of 200) | Strict successes | Mean call F1 |
|---|---:|---:|---:|---:|
| PhoWhisper-small, pretrained | 16.96 | 64 | 23 | 0.276 |
| PhoWhisper-medium, pretrained | 17.53 | 61 | 28 | 0.290 |
| **small-run1, beams 5** | **28.51** | **83** | **38** | **0.420** |

Paired per-case difference of the tuned model: +11.55 points against pretrained small (40 cases better, 12 worse, 148 tied; 95% interval +6.29 to +16.80) and +10.98 against pretrained medium
(41 / 13 / 146; +5.67 to +16.28). For scale, an earlier run with a different, pinned LLM backend scored 35.96 when given the human transcripts instead of ASR (the same backend scored 15.87 with
pretrained-small ASR), which bounds how much a perfect ASR could add. These system numbers use a local approximation of the metric, one run per row, and a development LLM backend; they are
comparable with each other, not with the leaderboard (about 95-97 for top teams).

### 5.6 Error examples (validation)

| Type | Gold | ASR |
|---|---|---|
| Dialect / fast speech (worst sample, 47% WER) | Tuần sau em ôn thi cuối kỳ nên cần chỗ ngồi học. Nếu đi xe buýt tới quán **Mọt Sách** cũng dưới nửa tiếng thì lưu luôn cả hai quán, không thì chỉ lưu **Nhã Văn** thôi ạ. | Tùng tôi em tới bí quyết rồi, hôm từ chỗ ngồi học, hứa thì xài bếp tới quán **đặt sách**, cũng hứa nửa tiếng thì ghi luôn cái hôm đó, không thì chỉ lưu **nhã văn** thôi ạ. |
| Spelled-out e-mail | ...gửi **nhom73 a còng example chấm test**... | ...gửi **nhóm bảy ba a còng Slan bò chẳng test**... |
| Very short, noisy | Nói chuyện với em vui thật đấy, cảm ơn em nhiều nha. | Vách truyện dự em dùi họp nha, dùm em em nhỉ nha. |
| Digit written as a word (counts as error, harmless) | Tắt hết đèn tầng **hai** đi... để nguyên **đèn** nha. | Tắt hết đèn tầng **2** đi... để nguyên **tiền** nha. |
| Digit-by-digit reading | Bật điều hoà phòng ngủ, để **26** độ nhé. | ...để **hai sáu** độ nhé. |

## 6. Metric definitions (appendix A)

- **Raw WER**: project metric (`codes/asr_tools/metrics.py`).
- **Normalized WER / CER**: both sides are converted to a canonical form: digits -> Vietnamese words by deterministic rules (times `8h30`, money `500k`, `1,5 triệu` -> "một triệu rưỡi", degrees,
  percent, dates, weekdays `thứ 4` -> "thứ tư"); ambiguous tokens (3+ digit house numbers, letters+digits like `VTV1`, phone numbers, bare `24h`) are left unchanged; spelling variants merged.
  Applied to 5,036 gold clips it changes 306 labels (6%) and leaves 22 clips with an ambiguous token. CER is character edit distance on the canonical text.
- **Critical tokens**: number words and digits, `rưỡi`, `kém`, `giờ`, `phút`, `đồng`, weekdays (`thứ`+number, `chủ nhật`), with context rules so that `không` (no), `bây giờ` (now), `đồng nghiệp`,
  `bác Ba`, `năm nay` and `thứ gì` are not counted. Error rate = reference critical tokens that are substituted or deleted / all reference critical tokens (insertions are not counted).
- **Name/text slots**: string arguments of the gold tool calls that occur verbatim in the gold request transcript (names, queries, message text). Recoverable if the same token sequence occurs in the ASR text
  (exact), or a window of similar length has token-F1 above 0.6 (fuzzy). Derived arguments (ISO times, ids) cannot be checked this way. **Number/time spans**: maximal runs of number/clock/money/weekday words in the gold transcript; recovered if the same canonical span occurs in the ASR text.
- These definitions are the author's and were corrected once during the work (a first version counted negations as numbers; critical-token error 7.11% -> 5.65% on validation). Unit tests: 93 for the metric and tools; full suite 317 tests pass.

## 7. Compliance with the competition limits

| Limit | Status |
|---|---|
| Total parameters < 6B, LLM < 5B | ASR 0.2417B + Qwen3.5-4B 4.6599B = **4.902B** (checked from the safetensors header) |
| Offline inference, deterministic decoding | Offline loading from a local folder; beam search, no sampling, fixed seed |
| <= 30 s per sample | ASR max 5.8 s (validation); the agent stage is separate (median 4 s) |
| Models and data before 2026-10-26; no external data, no public-test use | Public base model and organizer training split only; the split guard rejects any path outside `data/train` |
| Pinned revisions | Base revision pinned; tuned folder identified by per-file sha256 in the run manifest |

Not done yet: the tuned model is wired in only through a development flag of the validation pipeline. The public `infer` runner, Docker packaging and the offline image are not updated.

## 8. Threats to validity (what a reviewer should challenge)

1. **Selection on the hold-out.** Beam width, no-repeat-ngram, the best epoch and the choice of run 1 over the augmented runs were decided on the 100-sample hold-out (95% interval about +/-2 WER points). Its numbers are optimistic for the chosen configuration. Validation was computed only for the selected model (and for baselines), and nothing was tuned on it afterwards.
2. **Same distribution.** Validation and training come from the same dataset and probably the same generator; 97% of sentences are new, but scenario types, vocabulary and possibly voices are shared. Performance on the hidden test set cannot be measured (no labels) and may be lower.
3. **Single seed, single run.** No variance over training seeds; differences under about 0.5 WER points between variants should be treated as ties. The system comparison is one run per row; the nondeterminism of the LLM backend was not measured.
4. **Small slot counts.** 74 validation name/text slots and 199 number/time spans give wide intervals (for example 73.0% exact is roughly +/-10 points).
5. **Metric conventions.** Normalized WER and the critical-token rule are heuristics of the author; the digit-by-digit reading issue (section 5.2) shows the number metric is not perfect. Raw WER is the conservative, standard number.
6. **Approximate end-to-end score.** The local scorer and a quantized development LLM are not the official ones; the absolute value (28.51) says nothing about the leaderboard.
7. **Style of the output.** The model reproduces the dataset's mixed digit/word style (about 6% of labels contain digits). The downstream agent was developed on that style; a different style could change agent behavior.
8. **Speakers and recording conditions are unknown** (no speaker labels); robustness to reverb is weak (+9.2 points).

## 9. Status and planned work

Round 2 (plan: `plans/asr/ASR_ROUND2_PLAN.md`) has finished its diagnostics phase (this report's sections 5.2-5.4 and 6). Pending, in order: a cleaner label set and a
cross-validation dev fold; a controlled recipe sweep (label control, request oversampling, SpecAugment, learning rates, weight averaging/interpolation); a decision about waveform augmentation for reverb;
possibly prompt conditioning (low ceiling, section 5.4) and a medium-model pilot; then a final retrain and a paired end-to-end comparison against the 28.51 baseline. Known issue to resolve first: whether to
convert digits in labels to cardinal words (section 5.2, risk of contradicting digit-by-digit speech).

## 10. Artifacts and reproduction

| Artifact | Path |
|---|---|
| Tuned model (merged, fp16) | `.runtime/asr-finetune/small-run1/merged` (sha256 above), run settings and loss log in `run.json` |
| Round-1 WER reports | `reports/asr-ft-*.md` (baseline, run1, beams, no-repeat, aug, full-aug, validation) |
| Round-2 diagnostics | `reports/asr/phase1.md`, `phase1_tables.md`, `phase1_data/` (scores as JSON/Markdown, critical breakdown, coverage), `phase1_issues.md` |
| Per-clip hypotheses (1-best and 5-best) | `.runtime/asr-finetune/round2/phase1/hyp_{holdout,validation}.jsonl`; shifted: `hyp_holdout_shift_*.jsonl` |
| End-to-end runs | `reports/validation-agent-small-ft-beam5/` (tuned), `reports/validation-agent-dev/` (pretrained small), `reports/validation-agent-medium/`; ASR runs `reports/validation-asr-small-ft-beam5/` |
| Data manifests | `.runtime/asr-finetune/data/{train,holdout,validation}.jsonl`; splits `splits/{train_ids,val_ids,development_ids}.json` |

Reproduce (repo root, project `.venv`, PowerShell):

```powershell
.\training_code\asr_finetune\run_small.ps1 -Stage install          # peft + accelerate; transformers stays 4.57.1
.\training_code\asr_finetune\run_small.ps1 -Stage download         # PhoWhisper-small at the pinned revision
.\training_code\asr_finetune\run_small.ps1 -Stage data             # manifests + leakage check
.\training_code\asr_finetune\run_small.ps1 -Stage train -Run small-run1
.\training_code\asr_finetune\run_small.ps1 -Stage eval -Run small-run1 -Beams 5       # hold-out
.\training_code\asr_finetune\run_small.ps1 -Stage validate -Run small-run1 -Beams 5   # validation (use once)
# diagnostics of section 5.2-5.4
.\training_code\asr_round2\run_phase1.ps1 -Stage tests            # 93 unit tests
.\training_code\asr_round2\run_phase1.ps1 -Stage decode-holdout   # then score-holdout (stops if raw WER != 11.91%)
.\training_code\asr_round2\run_phase1.ps1 -Stage decode-validation  # then score-validation (stops if != 13.20%)
# system effect (section 5.5)
python -B -m codes.agent.prepare_asr --split train --ids-file splits\val_ids.json --asr-python .\.venv\Scripts\python.exe `
  --asr-model-dir .runtime\asr-finetune\small-run1\merged --asr-beams 5 --output-dir reports\validation-asr-small-ft-beam5
python -u -B -m codes.agent.benchmark --model qwen3.5 --backend ollama --ollama-model qwen3.5:4b --suite splits\val_ids.json `
  --protocol grounded --constrain-json --guard-mode enforce --demonstrations configs\agent_demonstrations_v1.json `
  --text-mode verified_asr --recognition-run reports\validation-asr-small-ft-beam5 --seconds 28 --output-dir reports\validation-agent-small-ft-beam5\qwen35-asr
```

Training and decoding are deterministic up to GPU nondeterminism (fixed seeds, `torch.use_deterministic_algorithms`); exact bit-for-bit reproduction of the merged weights was not tested on a second machine.
