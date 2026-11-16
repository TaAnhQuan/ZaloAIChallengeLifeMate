# Q2: argument conventions v3 (Nov 14, 2026)

Task Q2 of [`OPEN_WORK_DIVISION.md`](OPEN_WORK_DIVISION.md): the missing/extra-key errors of the 200-case baseline (12 extra-key and
12 missing-key problems). Rules come from the training pool (`splits/train_ids.json`, 1,310 records); validation only chose the
failure class and measures the result. Baseline for every number: `reports/policy-ab-v1/wsl3060-release-baseline` (RTX 3060, 38.79; see
[`WSL_GPU_BASELINE_PLAN.md`](WSL_GPU_BASELINE_PLAN.md)). Policy v2 (`configs/argument_policy_v2.json`) stays the baseline.

## Where the key errors are (baseline)

| Kind | Tool.key | Samples | Pool: gold has the key in |
|---|---|---:|---|
| missing | `calendar.list_events.date_from/date_to` | 3 | 16% of 88 calls (v2 always drops them) |
| missing | `smart_home.get_status.room` | 3 | 7% of 92 calls (v2 always drops it) |
| extra | `contacts.search.query` | 4 | 88% of 200 calls |
| extra | `ewallet.transfer.note` | 1 | 7% of 29 calls (v2 keeps it: write tools use a 5% threshold) |
| extra | `home_automation.create_rule.title`, `notes.create.title` | 3 | 88% / 96% (keep; gold omits them only in 4-12% of cases) |
| singles | `fitness.log_workout.time`, `bike_rental.find_bikes.near`, `maps.get_route.mode`, `phone.recent_calls.missed_only`, `flights.book.seat_class`, `food_delivery.place_order.address` | 1 each | no rule: outliers or unsupported by the pool |

## What the pool says when gold keeps or drops the key

- **`calendar.list_events` dates**: gold passes the day when the user *asks about a day's schedule* ("tối nay mình có lịch đi xem phim không", "xem lịch
  thứ ba tuần sau"); it passes nothing when the list is an internal step of a cancel/reschedule ("huỷ lịch họp team", "dời lịch ăn sáng"). A schedule-question
  pattern fires on 8 pool calls: gold keeps the dates in **7**, drops them in 1 (precision 0.875, recall 0.5). The modify-verb pattern is useless (fires on 55, keeps in 3).
- **`contacts.search` query**: gold lists all contacts (no query) when the request is about e-mail, where the address is needed. "email/mail/thư" fires on 16 pool
  calls: no query in **13**, a query in 3 (precision 0.81). "danh bạ" alone is not reliable (no query in 2 of 6), so it is not used.
- **`smart_home.get_status` room**: no request pattern separates the 6 present calls from the 86 absent ones (best precision 0.19: status-question words fire on 27 calls, 5 keep the room). Left as v2 (always dropped).
- **Write-tool threshold**: raising the 5% limit to 10% adds exactly one key, `ewallet.transfer.note` (2 of 29 gold calls have it); 15% would add two more (`robot_vacuum.start.mode`, `video_meeting.create.attendees`), which are not justified by the baseline and are not included.

## What was built (opt-in; v2 stays the default)

- `codes/agent/argument_policy.py`: documents of **version 2** may carry `keep_if_request` and `drop_if_request` rules (tool -> keys + regex, matched case-insensitively on the
  NFC request text). Version 1 documents behave exactly as before (`apply(..., request_text="")`); required keys are never dropped; the controller still keeps the
  model's action when the reduced one fails `env.validate`. `fired()` names the matching rules for the trace.
- `codes/agent/runner.py`: passes `request.request_text` to the policy; trace event `argument_policy` now also records `rules` (and is emitted when a keep_if rule fired).
- `codes/evaluation/argument_policy_v3_build.py` → `configs/argument_policy_v3.json` (recommended: v2 + `ewallet.transfer.note` + the schedule-question rule) and
  `configs/argument_policy_v3_contacts_email.json` (additionally the e-mail rule; see the result). A rule is written only if its pool precision is at least 0.75, with
  the counts stored in the file (`rule_evidence`). The patterns were written from pool examples; validation did not choose or tune them.
- Tests: `tests/test_argument_policy_conditional.py` (14), one assertion in `tests/test_argument_policy.py` updated (version 2 is now valid, version 3 is rejected).
- Use: `--argument-policy configs/argument_policy_v3.json` on the benchmark; `release_config` loads the same file type. `configs/release_agent_v1.json` is **not** changed (minhnk7 decides).

## Result of the 200-case A/B run

### Run 1: `wsl3060-argument-v3` (v3 with all three parts, including the e-mail rule)

Same machine, kernel profile and flags as the baseline (`wsl3060-release-baseline`, 38.79), `--argument-policy configs/argument_policy_v3_contacts_email.json`:
**39.82** (state matches 98, fully correct 61 vs 59, deadline stops 41 vs 43). Per sample, 5 of 200 scores changed:

| Sample | Change | Cause |
|---|---:|---|
| train_1516 | +1.00 | `keep_if_request` kept `date_from/date_to` ("tôi có lịch gì không?"): a target sample |
| train_0640 | +0.40 | same rule ("xem lịch hôm nay"): a target sample |
| train_0574 | +0.33 | `ewallet.transfer.note` dropped by the 10% write threshold: a target sample |
| train_0508 | **-0.67** | `drop_if_request` dropped the `contacts.search` query ("soạn thư nháp gửi vợ anh"); the model saw the whole contact list and asked a clarification instead of acting |
| train_0389 | +1.00 | deadline noise in both runs; no rule fired |

The rule also fired without effect on train_0165 (calendar, 0 -> 0). Attributable to v3: +1.07 sample points = **+0.53 score points**; the rest is noise (train_0389).
The e-mail rule has 81% pool precision, but the pool only measures whether gold has the key, not what the model does after it sees the whole list; on the single
validation sample it fired on, the outcome was worse. One sample is thin evidence either way, so the decision is conservative: **the recommended `argument_policy_v3.json` leaves
that rule out**, and `configs/argument_policy_v3_contacts_email.json` keeps it for anyone who wants to test it on more cases.

### Run 2: `wsl3060-argument-v3b` (recommended v3: date rule + `ewallet.transfer.note` only)

`reports/policy-ab-v1/wsl3060-argument-v3b`, `--argument-policy configs/argument_policy_v3.json`, otherwise identical to the baseline run (38.79):
**40.40** (state matches 99 vs 98, fully correct 62 vs 59, deadline stops 43 vs 43, median latency 17.7 s). Per sample, 6 of 200 scores changed:

| Sample | Change | Cause |
|---|---:|---|
| train_1516 | +1.00 | `keep_if_request` kept the date filter: same fix as run 1 |
| train_0640 | +0.40 | same: same fix as run 1 |
| train_0574 | +0.33 | `ewallet.transfer.note` dropped: same fix as run 1 |
| train_0211 | +1.00 | deadline in both runs, no rule fired (noise) |
| train_0389 | +1.00 | same (noise) |
| train_1481 | -0.50 | finish -> deadline, no rule fired (noise) |

The three attributable fixes are exactly those of run 1, so they replicate. Attributable effect: +1.73 sample points = **+0.87 score points**; the other +0.75 of
the headline +1.61 is deadline noise on three samples where no rule fired (same size as the noise seen in the Q3 run). The date rule fired on three samples
(train_0165 without effect) and never hurt; no sample got worse because of a rule.

## Verdict

- **Adopt `configs/argument_policy_v3.json`** (v2 + `ewallet.transfer.note` + the schedule-question keep rule): about +0.9 points, replicated in two runs, no regression traced to it. This is the Q2 candidate
  for the combined run (F). Wiring: change `"argument_policy"` in `configs/release_agent_v1.json` to the v3 file (minhnk7's file; `release_config.py`, `predict.py` and `docker_predict.py`
  load it unchanged because every entry point goes through `run_sample`, which now passes the request text to the policy).
- **Do not adopt the e-mail rule** (`argument_policy_v3_contacts_email.json`): -0.67 on its only validation case. It may still be right (pool 13 of 16), but the evidence here is one case that went the wrong way.
- **Not solved:** the `smart_home.get_status` room key (3 samples; no request pattern in the pool), the wrong-ID and free-text errors (Q3), and `contacts.search` queries on non-e-mail requests (3 extra-query samples).
- These numbers are from one machine (RTX 3060, 28 s budget); A/B comparisons elsewhere need their own baseline. Interaction with other candidate flags is untested until the combined run.
