# One-day harness fixes — November 10, 2026

Goal: raise the local score as far as possible today, using controller and runtime changes only (no fine-tuning).
Every fix is an opt-in flag, derived from the training pool or label-free measurements, and scored on all 200
validation cases. Context: [ERROR_ANALYSIS.md](../../agent/ERROR_ANALYSIS.md).

## Where we are (gold text, 200 validation cases)

| Run | Local score |
|---|---|
| Baseline | 35.61 |
| + argument policy v1 (fix 1) | 38.81 |
| + clarification policy v1 (fix 2) | **40.77** |

Points still lost: argument mismatch 27.5, missed clarification 7.4, deadline 6.5, missing call 5.7, extra write 4.7.
With fresh ASR the baseline was 15.87; ASR costs about 20 points.

**The 70–80 target is not reachable today.** All remaining argument errors together are worth 27.5 points on gold
text, and the real pipeline runs on ASR text. Copying from similar training examples doesn't work either: the nearest
training request uses the same tools in only 57 of 200 validation cases (612 distinct tool sequences in 1,310 records).
Reaching 70+ would need multi-day work: fine-tuning on the training trajectories, better ASR, or both.

## Plan for today (in order; GPU runs are serial, about 50 min each)

- [x] **1. Argument policy v2: drop lookup filters gold usually omits.** **Result: 40.77 → 42.11 (+1.34).** The new
  drops fired in 29 samples; 15 changed score (11 up, 4 down), and no other sample changed. The 4 losses are the
  minority cases where gold does pass the filter (e.g. `calendar.list_events` with a date). Matched calls 230 → 246,
  strict successes 53 → 57. Run: `reports/policy-ab-v1/gold-argv2-clarify`.
  - For read tools only, drop optional keys gold includes in < 30% of training-pool calls. Reads can't change app
    state, so this can't break a state hash.
  - It adds 7 keys: `calendar.list_events.date_from/date_to` (14/88), `smart_home.get_status.room` (6/92),
    `weather.get_forecast.location` (6/53), `weather.get_current.location` (2/13), `home_security.list_alerts.since`
    (1/20), `appliances.list.type` (1/17).
  - Writes keep the v1 rule (< 5%).
  - These keys account for 28 of the 42 remaining extra-argument errors. Expected gain: +2 to +4.
- [x] **2. ~~Kernel profile v2 tuned on a long prompt.~~ Replaced: the cause was GPU memory, not kernel settings.**
  A profile captured after a 10k-token neutral prefill was just as slow (19.8 s at 10k tokens). Logging memory showed
  the real cause. With the profile, PyTorch's caching allocator fragments as prompt lengths vary: reserved memory
  reached the 8 GB card's limit at ~8.6k tokens (7.9 GiB reserved, only 4.5 GiB in use). Windows then spills GPU
  memory to system RAM and prefill slows 4–7×. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fixes it with
  profile v1: 10k tokens 21.3 s → 3.6 s, reserved 4.6 GiB. It changes allocation only, not kernel arithmetic, so
  D5 repeatability holds. The backend now sets it by default and records it in provenance. This is a laptop
  artifact (the 24–32 GB target GPUs have headroom), but it inflated every local deadline count so far. The
  long-prompt capture tool was removed.
  **Result (step 1 settings + allocator fix): 42.11 → 43.79 (+1.68).** All 5 changed samples were previous
  deadline cases and all went up; the other 168 were identical. Deadlines 32 → 23, max latency 63.1 s → 30.4 s,
  median 13.5 s → 12.9 s. The 21 samples still hitting the deadline need more turns than 28 s allows (3–4 s/turn),
  so further gains need faster turns (prefix reuse, `causal_conv1d`). Run: `reports/policy-ab-v1/gold-argv2-clarify-alloc`.
  - Original plan (kept for the record):
  - Warm up on a long neutral prompt (~10k tokens) first, then capture the profile, so the pinned settings suit long
    prompts. Keep the fixed-profile repeatability from D5.
  - Prefill probe (synthetic tokens): profile v1 takes 18 s at 10k tokens, against 3.6 s when tuned. Without any
    profile, the first prompt in each new length range spends 10–28 s re-tuning.
  - 13 samples are still lost mainly to the deadline (6.5 points), with more partly truncated. Expected gain: +3 to +6.
  - Fallback if the capture misbehaves: no profile, plus a startup warm-up across 2k–12k tokens. Re-runs can then
    differ slightly (organizers average 5 runs).
- [x] **3. Clarification policy v1.1.** **Result: no change on validation (43.79 → 43.79).** It fired in the same 10
  samples as v1. The "Mai" regression it was meant for says "chị Mai bên pháp chế", not the contact's stored name
  "Mai Pháp chế", so a whole-word name match can't resolve it. Kept in the final configuration because the
  training-pool evidence supports it (request names exactly one candidate → gold acts 9, asks 1).
  Run: `reports/policy-ab-v1/gold-argv2-clarify11-alloc`. Original description: Treat a multi-result contact search as resolved when the request text contains
  exactly one candidate's full name. Check against the training-pool evidence (56 asks, 1 act) first. Small (~+0.5).
- [x] **4. Final measurement on fresh ASR text.** **Result: 15.87 → 18.49 (+2.62).** The final configuration is
  argument policy v2, clarification policy v1.1, kernel profile v1 and expandable segments. On gold text the same
  configuration scores 43.79, so ASR now costs 25.3 points: 39 samples are fully right on gold text but not on ASR
  text, against 4 the other way round. ASR + agent time: median 9.7 s, p95 29.0 s, max 30.1 s; 197/200 within 30 s
  (laptop, excludes startup). The 15.87 baseline used the older setup, so this compares all of today's changes
  together. Run: `reports/policy-ab-v1/asr-argv2-clarify11-alloc`. Original description: with everything enabled. This is the number that predicts the real
  submission.
- [x] **5. Record results** here and in `ERROR_ANALYSIS.md`, and commit. Push only when asked.

Expected end of day: about 46–50 on gold text and roughly 22–28 on ASR text. These are estimates, not measurements.

## End-of-day summary (200 validation cases, local approximate score)

| Configuration | Gold text | ASR text |
|---|---|---|
| Nov 9 baseline | 35.61 | 15.87 |
| + argument policy v1 | 38.81 | |
| + clarification policy v1 | 40.77 | |
| + argument policy v2 (lookup filters) | 42.11 | |
| + expandable CUDA segments (memory fix) | 43.79 | |
| + clarification policy v1.1 (final) | 43.79 | **18.49** |

**Where the remaining points go.** On gold text, wrong arguments cost 27.9 points: mostly time arithmetic
(`reminders.create.time`), paraphrased free text and unresolved places. Missed clarifications cost 6.5, missing calls
5.6, extra writes 5.3. **The biggest single loss in the real pipeline is ASR (25.3 points)**, which is TaAnhQuan's
workstream. Agent-side gains on gold text only partly carry over to ASR text.

## Nov 11: agent fixes + TaAnhQuan's small-run1 ASR (branch `agent/combined-asr`)

`asr/recompute-WER` merged into the agent work (merge `02b52c5`; conflicts in backend, runner, benchmark and the
work-division plan). small-run1 weights from the private HF repo
`ZaloAIChallengeTeam/lifemate-phowhisper-small-lora-merged` @ `d54d58d1`, all 11 files verified against
`saved_models/asr/model_manifest.json`. Fresh validation decode, beam 5 (`reports/validation-asr-small-run1-beam5`):
raw WER 13.22%, reproducing the reported 13.20%.

| Same final agent configuration, 200 validation cases | Local score | Matched calls | State match | Strict | ASR+agent within 30 s |
|---|---|---|---|---|---|
| Old ASR transcripts (`validation-asr-v1`) | 18.49 | 124 | 62 | 30 | 197 |
| **small-run1 transcripts** | **33.13** | 203 | 88 | 46 | 175 |
| Gold text | 43.79 | 268 | 114 | 59 | 194 |

- small-run1 adds **+14.64** and cuts the ASR loss from 25.3 to 10.7 points. For comparison, TaAnhQuan's own
  end-to-end score with small-run1 and the Ollama agent (no agent policies) was 28.51.
- 25 samples exceed 30 s once ASR time is added (median 16.1 s, max 33.2 s). They carry only 0.66 points, mostly
  deadline cases already at 0. If all 25 scored 0, the score would be **32.47**. The benchmark caps only the agent
  at 28 s; release mode's per-sample clock includes ASR, so those samples would be cut off rather than run late.
- With clearer requests the model attempts more of the task: deadlines in the first 124 samples rose from 10 to 24.
  Faster turns are now worth more than before.
- Run: `reports/policy-ab-v1/asr-smallrun1-argv2-clarify11-alloc`.

**Number hints (`--number-hints`, TaAnhQuan's `codes/vi_text`) on the same setup: 33.13 → 33.75 (+0.61).**
Scoring samples over 30 s as 0: 32.47 → 33.42 (+0.95). Hints were added to 52 of 200 requests; only those changed
(5 up, 4 down; the other 148 were identical). The 4 losses had correct hints ("mười giờ" → 10:00); the changed prompt
made the model act differently (left out an event end time, reordered steps). This is a small effect, consistent in
direction with TaAnhQuan's +1.38 using the Ollama agent (95% interval +0.05 to +3.12), but not clearly beyond
prompt-change noise in either run. Within 30 s: 175 → 180. Run: `reports/policy-ab-v1/asr-smallrun1-argv2-clarify11-alloc-hints`.

## Not today

Fine-tuning, a date/time arithmetic helper (most date errors are wrong times of day; only 2 samples fail on dates
alone), prefix KV caching (needs care with Qwen3.5's recurrent layers), and the `causal_conv1d` install. ASR quality
is TaAnhQuan's workstream.
