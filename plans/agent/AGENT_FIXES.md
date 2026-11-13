# Agent fixes to the Nov 14 code freeze — November 11, 2026

Follows [`archive/agent/ONE_DAY_FIXES.md`](../archive/agent/ONE_DAY_FIXES.md). Same rules: each fix is an opt-in flag,
derived from the training pool (`splits/train_ids.json`) or label-free measurements, and scored on all 200 validation
cases. Branch `agent/combined-asr`. Code freeze Nov 14; Docker due Nov 16, 23:59 (UTC+7).

## Starting point

Real pipeline (small-run1 ASR, beam 5) with argument policy v2, clarification policy v1.1, the GPU memory fix and
number hints: local score **33.75** (`reports/policy-ab-v1/asr-smallrun1-argv2-clarify11-alloc-hints`). Points lost
by primary cause (`reports/policy-ab-v1/error-analysis-smallrun1-hints`):

| Cause | Points | Samples |
|---|---|---|
| Argument mismatch | 30.3 | 68 |
| Missing call | 7.8 | 17 |
| Missed clarification | 6.0 | 12 |
| Deadline | 5.5 | 11 |
| Extra write | 5.1 | 13 |
| Unneeded clarification | 4.0 | 8 |
| No action / out of scope / other | 7.6 | 23 |

The most common argument problem is `contacts.search.query` (15 calls), ahead of `reminders.create.time` (7).
Missing calls are mostly misread requests (wrong flight action, wrong app), with no cheap rule.

## Fixes

- [x] **1. Canonical contact query (`--contact-canonical`).** Training pool: all 176 gold `contacts.search` calls
  with a query use the contact's stored name exactly ("anh Tuấn" → `Tuấn`, "cô Mai" → `Cô giáo Mai`, "mẹ" → `Mẹ`),
  always capitalised. The scorer matches `query` exactly; the tool matches substrings ignoring case and accents.
  So the agent finds the right contact but its call still counts as wrong. The controller (a) capitalises a
  lowercase query, and (b) when the results all share one stored name that differs from the query, searches again
  with that name. The extra call is a read: it can't change state, and it raises call F1 because a matched call
  is added. Validation has 6 such calls on ASR text and 8 on gold text. Code:
  [`codes/agent/contact_resolution.py`](../../codes/agent/contact_resolution.py).
  **Result: 33.75 → 34.22, but the fix itself is worth about 0.** It fired in 8 samples: matched calls 200 → 206,
  mean call F1 0.475 → 0.480. Only one of the 8 changed score (`train_0508`, −0.03: gold searched without a query).
  The others had no state match, and the score multiplies F1 by the state check, so better call F1 alone earns
  nothing. The +0.47 comes from `train_0398`, where the fix didn't fire: it hit the deadline in both runs and
  finished a different amount of work. That is deadline timing noise. Kept on, since it is neutral on score and
  helps the organizers' tie-break (call F1 without the state check). Run:
  `reports/policy-ab-v1/asr-smallrun1-argv2-clarify11-alloc-hints-contact`.
- [x] **2. Recovery after an empty contact search (`--contact-recovery`).** No gold contact search in the training
  pool returns nothing, so an empty result means the query is wrong (ASR noise such as "ka Lan" or "Út Phan", or an
  honorific). The controller lists the contacts (a search without a query, which gold itself uses in 24 calls) and,
  if one stored name clearly resembles the query (honorifics ignored, accent-folded word similarity ≥ 0.75, ahead
  of the runner-up by ≥ 0.15), searches with that name. Otherwise the model sees the full list. Training-pool
  calibration against the real contact lists: honorific forms from the request text: 20 correct, 7 abstain,
  0 wrong; names from the old noisy ASR (WER ~35%): 42 correct, 29 abstain, 4 wrong. Validation has 10 empty
  searches on ASR text, 6 of them followed by an unneeded question.
  **Result: 34.22 → 34.83 (+0.61), all from the fix.** It fired in 7 samples (4 found a name, 3 only listed the
  contacts). Every sample whose score changed is one of the 7, and none got worse: `train_1209` 0 → 0.50 (state now
  matches, the agent finishes instead of asking), `train_1080` 0.50 → 0.80, `train_0390` 0.33 → 0.75. Matched calls
  206 → 212, state matches 90 → 91. Run: `reports/policy-ab-v1/asr-smallrun1-argv2-clarify11-alloc-hints-contact-recovery`.
- [x] **3. Release path carries every setting.** `docker_predict.py` (the Docker draft's loop) passed neither policy
  nor any flag except demonstrations. Now [`configs/release_agent_v1.json`](../../configs/release_agent_v1.json)
  holds guard mode, demonstrations, both policies and the four flags. It is loaded by
  [`codes/agent/release_config.py`](../../codes/agent/release_config.py), which rejects unknown keys and missing
  files, and is read by `docker/predict.py` and the timing notebook (`docker/make_notebook.py`, regenerated), so both
  outputs use the same settings. Their SHA-256s are printed at startup. Tests: `tests/test_release_config.py`. After
  the results below, all four flags are on (number hints, date hints, contact canonical, contact recovery).
  - Still open: `codes/agent/predict.py` (the warm-worker entrypoint chosen in D2) doesn't read this file, so D2 and
    the Docker draft disagree on the release entrypoint. Decide which one ships.
  - Still open: `docker_predict.py` gives the agent at least 5 s even when ASR took longer than 23 s, so such a
    sample can exceed 30 s.
- [x] **4. Date hints for relative day words (`--date-hints`).** Of the 19 date/time argument errors on ASR text,
  about 8 have the wrong day for "mai" (tomorrow), "thứ bảy này" or "thứ ba tuần sau", and 4 need an appointment
  time from the calendar that the model never looked up (not addressed). A `DATE_READINGS` block after the request
  gives the calendar date of each relative day word, computed from `current_time`
  ([`codes/agent/date_hints.py`](../../codes/agent/date_hints.py)). Conventions come from training-pool gold dates:
  "sáng/chiều/tối mai" = today + 1 (102/104); "thứ X này" = this Monday–Sunday week (4/4); "thứ X tuần sau/tới" =
  next week (8/9); a bare weekday = the next such day after today (16/21). "Mai" as a name is excluded (honorific or
  person word before it, capitalised mid-sentence). Training-pool precision where gold has a date: "mai" 163/166,
  weekdays 28/33.
  **Result: 34.83 → 35.16 (+0.33), all from the fix.** The block was added in 34 samples. One changed score:
  `train_0614` 0 → 0.67 ("thứ bảy này", the state now matches). None got worse. Deadline stops fell 27 → 20, but
  only 2 of those samples had a date block and neither changed score, so that is run-to-run timing, not the fix.
  Run: `reports/policy-ab-v1/asr-smallrun1-argv2-clarify11-alloc-hints-contact-recovery-dates`.
- [ ] **5. Faster turns for the deadline samples.** Measured on a rented RTX 3090
  ([`GPU_RENTAL_SESSION.md`](GPU_RENTAL_SESSION.md)): with a 120 s budget NF4 scores 35.72, so deadlines cost about
  0.6 points on this hardware. Output tokens cost ~65 ms each on the laptop even unconstrained (model-step overhead,
  CPU-bound); the JSON constraint added ~30-40 ms more.
  - [x] `JsonActionProcessor` (`codes/agent/constraints.py`, now the default): identical mask built faster, ~15 ms
    per output token instead of ~30-40 ms in a probe. 200-case run
    (`...-contact-recovery-dates-fastjson`): **35.16, identical calls in all 179 samples without a deadline stop in
    either run**; deadline stops 20 → 21 and median latency 13.0 → 13.2 s. Fitted output-token cost 80.6 → 64.8 ms, but
    the laptop's run-to-run timing varies more than the gain (prompt reading 2,288-3,010 tokens/s across five runs of
    the same model code), so the run shows no measurable latency change. Kept: same output, cheaper per token.
  - [ ] Not tried: CUDA graphs / `torch.compile` with a static cache, `causal_conv1d`, shorter prompts.

- [x] **6. Demonstrations chosen per request (Nov 13).** Error breakdown of the release-behaviour run
  (`reports/policy-ab-v1/error-analysis-warmup`): arguments still lose 29.9 points in 68 samples, a long tail of
  per-tool conventions (reminder wording, ride destinations, date formats, which optional keys gold includes). The
  5 static demonstrations show the same scenarios for every request. A bank of all 1,310 training-pool trajectories
  ([`configs/agent_demonstration_bank_v1.json`](../../configs/agent_demonstration_bank_v1.json), built from labels by
  [`codes/agent/demo_retrieval.py`](../../codes/agent/demo_retrieval.py)) supplies up to 4 examples per request by
  TF-IDF similarity of the request text, only examples whose tools are all installed, ~6,000 characters (same
  prompt size as the static set). Training-pool leave-one-out on old noisy ASR text: the retrieved examples cover
  every gold tool in 62% of records, the static 5 in 16%.
  - **Retrieved only: 35.16 → 40.45 (+5.29).** State matches 92 → 101, fully correct 45 → 61; 31 samples better,
    16 worse (sign test p = 0.04). Deadline stops 21 → 24, median latency 13.1 → 12.5 s. Run:
    `...-dates-fastjson-retrieval`.
  - **Caveat: validation is closer to the training pool than the public test.** Median best-match similarity 0.24
    vs 0.20; near-copies (> 0.6) 4% vs 1%. By best-match similarity: < 0.20, 78 samples, −3.8 points each (weaker
    than the static set); 0.20-0.30, +9.2; 0.30-0.45, +3.3; ≥ 0.45 (30 samples), +24.1. Reweighted to the
    public test's mix: about **+2.7**, not +5.3. Not tuning a similarity cutoff on these validation results.
  - **Weak matches checked on the training pool (Nov 13, Q1): no cutoff.** 200 training-pool records
    ([`splits/retrieval_tuning_ids.json`](../../splits/retrieval_tuning_ids.json), `random.Random(0)`) left out of a
    1,110-example bank, gold request text, release flags. Retrieved **53.20** vs static 5 **41.80**. Retrieval is ahead
    in every similarity bucket: < 0.15 +3.0 per sample (21), 0.15-0.20 +0.2 (40), 0.20-0.25 +3.2, 0.25-0.30 +6.0,
    0.30-0.35 +6.5, 0.35-0.45 +13.3, ≥ 0.45 +28.7 (59). Falling back to the static 5 below a cutoff t only lowers the
    fold score (t = 0.15: 52.88; 0.20: 52.84; 0.30: 51.59). So the −3.8 points on validation's weak matches is noise,
    not a trend, and the +2.7 public-test estimate above is likely pessimistic. Runs:
    `reports/retrieval-tuning/fold-gold-{bank,static}` (bank file `.runtime/retrieval-tuning/bank_minus_fold.json`,
    built with `demo_retrieval --prepare --leave-out splits/retrieval_tuning_ids.json`).
  - Mix: the static 5 first, then the 3 most similar (`configs/agent_demonstrations_mix_v1.json`), so a request with
    no similar scenario still sees the general examples. ~1,100 more prompt tokens per step. **39.17**: state 99,
    fully correct 54, deadline stops 35 (longer prompt, laptop). Low-similarity requests still lose (−2.2 points
    each), so the static examples do not fix that; reweighted to the public test ≈ +2.4. Run: `...-dates-fastjson-mix`.
  - **Release: retrieved only** (`configs/release_agent_v1.json` → the bank). Better than the mix on score, fully
    correct samples and deadlines; the mix file stays for reference.

- [x] **7. Ask which item when several fit (`--ask-when-ambiguous`, rejected, off).** After retrieval, clarification
  is the second-largest loss (missed 8.0 points in 16 samples, unneeded 5.0 in 10). Most missed ones are "which
  one?" cases: several listed items fit the description and gold asks for the item's ID. Training pool: after a
  list of 2+ items gold acts 661 times and asks 102 (≈60 of them contacts, already handled by the clarification
  policy); the non-contact asks are semantic (two kitchen appliances, two meetings at the same time), so no string
  rule. Tried a sentence added to prompt rule 3 instead (`codes/agent/prompts.py` `AMBIGUITY_RULE`).
  **Result: 40.45 → 39.73, no effect on its target**: samples with a question 21 → 21, missed 16 → 15. All 20
  changed samples (10 better, 10 worse) are ones where neither run asked: the longer prompt shifts unrelated
  choices. So a prompt edit alone moves about ±0.7 points. Run: `...-dates-fastjson-retrieval-ambiguous`.
  Also checked offline on the training pool and dropped: a default source account for transfers (gold uses the
  payment account 45 times, savings 25, depending on the request) and adding history turns to the retrieval query
  (tool coverage for records with history 58% → 46-50%).

Not planned: missing calls (understanding errors), the email/chat convention of searching contacts without a query
(10 of 15 such training-pool calls, too weak to act on), fine-tuning.

## Results

| Run (ASR text, 200 validation cases) | Local score | Run |
|---|---|---|
| Starting point | 33.75 | `asr-smallrun1-argv2-clarify11-alloc-hints` |
| + fix 1 (contact canonical) | 34.22 (fix effect ≈ 0; +0.47 is deadline noise) | `asr-smallrun1-argv2-clarify11-alloc-hints-contact` |
| + fix 2 (contact recovery) | 34.83 (+0.61, all in samples where it fired) | `asr-smallrun1-argv2-clarify11-alloc-hints-contact-recovery` |
| + fix 4 (date hints) | **35.16** (+0.33, all in samples where it fired) | `asr-smallrun1-argv2-clarify11-alloc-hints-contact-recovery-dates` |
| + faster JSON constraint | 35.16 (identical calls where no deadline) | `asr-smallrun1-argv2-clarify11-alloc-hints-contact-recovery-dates-fastjson` |
| Same, kernels pinned by load-time warm-up instead of the saved profile (release behaviour) | 35.58 (3 samples differ: 2 better, 1 worse; kernel numerics, not a fix) | `...-dates-fastjson-warmup` |
| + fix 6, retrieved demonstrations instead of the static 5 (release) | **40.45** (+5.29 vs 35.16; ≈ +2.7 at the public test's similarity mix) | `...-dates-fastjson-retrieval` |
| fix 6 variant: static 5 + 3 retrieved | 39.17 (35 deadline stops; ≈ +2.4 at the public test's mix) | `...-dates-fastjson-mix` |
| fix 6 + fix 7 (ask when ambiguous) | 39.73 (questions unchanged; prompt-change noise; off) | `...-dates-fastjson-retrieval-ambiguous` |
| Training fold (200 training-pool records, gold text): retrieved vs static 5 | 53.20 vs 41.80 (no similarity cutoff helps; Q1 no change) | `reports/retrieval-tuning/fold-gold-{bank,static}` |
