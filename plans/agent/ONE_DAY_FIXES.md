# One-day harness fixes — November 10, 2026

Goal: raise the local score as far as possible today, using controller and runtime changes only (no fine-tuning).
Every fix is an opt-in flag, derived from the training pool or label-free measurements, and scored on all 200
validation cases. Context: [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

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

- [ ] **1. Argument policy v2: drop lookup filters gold usually omits.**
  - For read tools only, drop optional keys gold includes in < 30% of training-pool calls. Reads can't change app
    state, so this can't break a state hash.
  - It adds 7 keys: `calendar.list_events.date_from/date_to` (14/88), `smart_home.get_status.room` (6/92),
    `weather.get_forecast.location` (6/53), `weather.get_current.location` (2/13), `home_security.list_alerts.since`
    (1/20), `appliances.list.type` (1/17).
  - Writes keep the v1 rule (< 5%).
  - These keys account for 28 of the 42 remaining extra-argument errors. Expected gain: +2 to +4.
- [ ] **2. Kernel profile v2 tuned on a long prompt.**
  - Warm up on a long neutral prompt (~10k tokens) first, then capture the profile, so the pinned settings suit long
    prompts. Keep the fixed-profile repeatability from D5.
  - Prefill probe (synthetic tokens): profile v1 takes 18 s at 10k tokens, against 3.6 s when tuned. Without any
    profile, the first prompt in each new length range spends 10–28 s re-tuning.
  - 13 samples are still lost mainly to the deadline (6.5 points), with more partly truncated. Expected gain: +3 to +6.
  - Fallback if the capture misbehaves: no profile, plus a startup warm-up across 2k–12k tokens. Re-runs can then
    differ slightly (organizers average 5 runs).
- [ ] **3. Clarification policy v1.1.** Treat a multi-result contact search as resolved when the request text contains
  exactly one candidate's full name. Check against the training-pool evidence (56 asks, 1 act) first. Small (~+0.5).
- [ ] **4. Final measurement on fresh ASR text** with everything enabled. This is the number that predicts the real
  submission.
- [ ] **5. Record results** here and in `ERROR_ANALYSIS.md`, and commit. Push only when asked.

Expected end of day: about 46–50 on gold text and roughly 22–28 on ASR text. These are estimates, not measurements.

## Not today

Fine-tuning, a date/time arithmetic helper (most date errors are wrong times of day; only 2 samples fail on dates
alone), prefix KV caching (needs care with Qwen3.5's recurrent layers), and the `causal_conv1d` install. ASR quality
is TaAnhQuan's workstream.
