# Error analysis of the 200-case validation baseline — November 9, 2026

Step 1 of decision D7 in [`OPEN_WORK_DIVISION.md`](OPEN_WORK_DIVISION.md). It feeds the fine-tuning go/no-go due Nov 11.

**Inputs:** the existing paired baseline in `reports/validation-agent-v1/` (Qwen3.5-4B NF4, same agent, gold text vs fresh
ASR; see `PAIRED_VALIDATION_BASELINE.md`). No new inference was run.

**Tool:** `codes/evaluation/error_analysis.py` (train-only, standard library, uses the scorer's matching rules; tests in
`tests/test_error_analysis.py`). It reproduces the scorer exactly (35.96 gold, 15.87 ASR) and gives each failed sample
one primary cause, so the lost points add up to 100 minus the score.

```bash
python -B -m codes.evaluation.error_analysis --run reports/validation-agent-v1/gold-report \
  --traces reports/validation-agent-v1/qwen35-gold --compare reports/validation-agent-v1/asr-report \
  --output-dir reports/error-analysis-v1-gold
python -B -m codes.evaluation.error_analysis --run reports/validation-agent-v1/asr-report \
  --traces reports/validation-agent-v1/qwen35-asr --output-dir reports/error-analysis-v1-asr
```

**Leakage rule:** fixes must be derived from the 1,310-sample training pool, not from these validation cases.
Validation only measures them. Every convention below was checked against training-pool gold calls.

## Where the points go

| Primary cause | Points lost, gold text | Points lost, fresh ASR |
|---|---:|---:|
| Right tool, wrong arguments | **37.99** | **34.10** |
| Missed clarification (should have called `sys.ask_missing_info`) | **10.50** | 7.00 |
| Missing call | 5.66 | **19.87** |
| No action at all (gold had calls) | 1.00 | **17.50** |
| Extra write call | 2.10 | 0.50 |
| Acted on an out-of-scope request | 2.00 | 1.50 |
| Stopped by the deadline with calls missing | 1.50 | 0 |
| Unneeded / wrong clarification | 2.50 | 3.50 |
| Extra read call | 0.79 | 0.17 |
| **Score** | **35.96** | **15.87** |

With gold text, 52 of 200 samples score fully. By request shape, gold-text scores are:

| Shape | Score |
|---|---:|
| No call (out of scope) | 73.3 |
| Single call | 50.4 |
| Multi-call (121 cases) | 32.4 |
| Clarification (26 cases) | 9.6 |

## Finding 1: the agent doesn't follow the label conventions for arguments

Of the 180 argument errors with gold text:

| Error kind | Count |
|---|---:|
| **Extra optional key** that gold leaves out | **97** |
| Fuzzy text below the token-F1 > 0.6 threshold | 27 |
| Wrong date/time | 26 |
| Wrong plain value | 11 |
| Wrong list/object | 8 |
| Missing key | 6 |
| Wrong ID | 4 |

**Extra optional keys.** The agent fills optional arguments that gold leaves out. In training-pool gold calls these keys
are almost never present:

| Argument | Present in training-pool gold calls |
|---|---|
| `reminders.create.repeat` | 0 of 88 |
| `bill_payment.list_bills.type` | 0 of 99 |
| `smart_home.get_status.room` | 6 of 92 |
| `calendar.list_events.date_from` | 14 of 88 |
| `weather.get_forecast.location` | 6 of 53 |
| `ride_hailing.book.payment` | 1 of 35 |
| `tasks.add.priority` | 1 of 33 |
| `alarm.create.label` | 1 of 67 |

The agent adds `repeat: "once"`, `type` filters on lookups, date ranges and `room` filters. In 15 samples this is the
*only* error; fixing it alone is worth about **4.75 points**. It also co-occurs with other errors in many more samples.
Read calls account for 54 of the 97 extra keys and write calls for 43.

The local matcher assumes exact argument-key presence, which the official text doesn't spell out. Omitting what gold
omits is correct under either reading.

**Other argument errors:**
- **Date/time:** mostly wrong arithmetic on relative times, e.g. one hour off on "trước … một tiếng"-style requests, or
  the wrong day.
- **Fuzzy text:**
  - Content that is too long, e.g. "Mang laptop trước lúc xe đón" vs gold "mang laptop".
  - Placeholders instead of looked-up values: `dropoff: "Chỗ hẹn cà phê"` where gold uses the address from the calendar
    event.
- **Values and IDs:**
  - Copy errors on long digit strings (an 11-digit phone number lost a digit; lottery numbers).
  - Diacritics dropped ("Da Nang").
  - Wrong quantities.
  - An invented e-mail domain.
  - The wrong item picked from a lookup.

## Finding 2: the agent guesses instead of asking

Gold asks for clarification in 26 validation cases. The agent missed 21, which costs 10.5 points.

- **About half:** a search returned several matches (two contacts named Lan, three news articles, three medication
  schedules), and the agent picked one. Gold calls `sys.ask_missing_info` with the ID parameter.
- **The other half:** a required value is ambiguous from the request or the history ("tắt bớt một cái", "đổi luôn",
  a workout type not stated). The agent fills it with a plausible value, often an ID that does appear in the history.
  Gold asks instead.

Because the IDs it uses are real, a simple "never use an ID you haven't seen" guard would not catch these. The rule
gold follows is about ambiguity: if more than one candidate fits, ask.

## Finding 3: ASR failures make the agent do nothing

With fresh ASR, 35 samples end with zero calls: the agent's first output is `finish`. The transcripts are often
unusable:

| Gold text | ASR |
|---|---|
| Tắt đèn bếp giúp tôi, rồi nhắn tin cho Lan… | các tiền bởi giúp tôi rồi chấn thành ra đây là tấn an cơm nhà nhé |
| Đặt xe bốn chỗ từ công ty đến chỗ hẹn cà phê… | đặt xe luống trộm thì công ty đứng xuống hạng chặt chẽ… |
| Gọi cho Bình giúp chị cái… | vợ cho bình giúp chị cái… |

Gold text vs ASR differs by **20.09 points**. 30 samples score fully only with gold text, and 2 only with ASR.

Two levers:
- **Better ASR (workstream D).** A model of up to ~1B parameters still fits the < 6B total.
- **An agent that tolerates noisy transcripts.** Sometimes the intent is recoverable ("vợ cho bình" → call Bình), and
  the agent should not default to doing nothing.

## Finding 4: re-reading the prompt dominates latency

| Measure | Value |
|---|---|
| Median prompt per model turn | 6,487 tokens |
| Median turn time | 4.2 s |
| Median turn time with ≤ 10 output tokens (almost pure prompt reading) | 2.9 s |

Every turn re-reads the whole prompt, including the static system text, tool schemas and examples. Deadline hits by
number of gold calls:

| Gold calls | Hit the deadline |
|---|---|
| 0–2 | 2 of 114 |
| 3 | 8 of 61 |
| 4 | 7 of 16 |
| 5+ | **9 of 9** |

As a primary cause the deadline costs only 1.5 points, because those samples usually also had argument errors. But it
will cap every multi-step sample once accuracy improves. **Caching the static prompt prefix between turns** (reuse its
KV cache) should cut most of the per-turn cost. This is an engineering change that doesn't affect outputs. It needs a
measurement, and attention to D5 repeatability.

## What this means for the fine-tuning go/no-go (D7, due Nov 11)

**Decision (minhnk7, Nov 9): no fine-tuning for now.** Proceed with the cheap fixes below. The evidence is kept for a later revisit.

**The evidence favours GO:**
- The largest losses are **convention mismatches with the labels**: which optional arguments to include, when to ask,
  how short `content` should be, and that lookups are unfiltered. These are learned directly from the 1,310 training-pool
  gold trajectories. They are hard to convey in a 6.5k-token prompt with five examples, and the current prompt-based
  agent already has that prompt.
- Training on **ASR transcripts of the training pool** (not gold text) would also teach robustness to noisy input.
  That addresses Finding 3 from the agent side.
- A fine-tuned model may need a much shorter prompt (no examples), which also helps Finding 4.

**The risk:** fine-tuning on the laptop's 8 GB is unproven, and there are five days left. Keep the cutoff (Nov 13) and
the prompt-based fallback.

## Cheap fixes on the laptop, in parallel (one factor at a time, each scored on all 200)

1. **Drop rare optional arguments.** Remove an optional argument when the training-pool gold includes that key in
   < 5% of calls for that tool, unless the user's words name it. This is a deterministic guard: no model change, no
   validation tuning. Expected gain ~5 points or more.
2. **Clarification rule in the prompt:** if a lookup returns more than one candidate the request doesn't disambiguate,
   or a required value isn't stated, call `sys.ask_missing_info` with that parameter instead of choosing. Up to ~10 points.
3. **Prefix KV caching** across turns. Latency only; measure it.
4. **Date helper in the context:** precompute today / tomorrow / weekday dates in the prompt, so relative dates don't
   rely on model arithmetic.

**Not addressed here:** ASR quality (workstream D, TaAnhQuan).
