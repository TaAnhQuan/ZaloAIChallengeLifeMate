# Q3: free-text arguments (Nov 14, 2026)

Task Q3 of [`OPEN_WORK_DIVISION.md`](OPEN_WORK_DIVISION.md): the 20 free-text argument errors of the 200-case baseline
(`reminders.create.content`, `sms.send.content`, `notes.create.content`, `tasks.add.title`, ...). Rules come from the
training pool (`splits/train_ids.json`, 1,310 records); validation only chose the failure class and measures the result.
Baseline for every number here: `reports/policy-ab-v1/wsl3060-release-baseline` (RTX 3060, local score 38.79; see
[`WSL_GPU_BASELINE_PLAN.md`](WSL_GPU_BASELINE_PLAN.md)).

## What the scorer does with free text

Free-text arguments are `x-match: fuzzy` (lowercase, NFC, token F1 > 0.6). **Free text does not enter the state hash**: in the
baseline, 10 of the 17 samples with a free-text mismatch still have `state_match = True` (the others fail the gate for other
reasons, e.g. a wrong ID or a deadline). A free-text error therefore costs call F1 only (one call of n), so the ceiling for Q3
is small (a rough estimate: all 17 fixed would be worth about +3 points).

## What the training pool says (gold values vs the request text)

| Key | Gold values | Verbatim in request | Words (gold / request) | Notes |
|---|---:|---:|---:|---|
| `reminders.create.content` | 88 | 59% | 4.5 / 25.9 | only the task phrase ("mang laptop", "đổ xăng"); 0% start with nhắc/thêm/tạo/ghi/đặt, 3% contain a time word |
| `tasks.add.title` | 33 | 33% | 7.8 / 31.2 | short task phrase, 0% start with a command stem, 0% contain a time word |
| `sms.send.content` | 67 | 9% | 7.8 / 27.1 | rewritten message; 27 of 67 start with "mai" (reschedule template: "mai <event> dời sang HH:MM nhé") |
| `notes.create.content` | 26 | 8% | 14.9 / 28.9 | rewritten, long |
| `chat_ott.send_message.content` | 64 | 19% | 11.0 / 24.6 | rewritten, 59% end with punctuation |
| `ewallet.transfer.note` | 29 | 100% when present | | present in only 7% of calls |

Most gold free text is a paraphrase of the request, not a span of it. Retrieved demonstrations (fix 6) already teach the
template-like cases (reschedule + SMS), which is where the 40.45 gain came from.

## The 17 free-text mismatches in the baseline, by kind

- **Optional key present, gold has none (4):** `ewallet.transfer.note`, `home_automation.create_rule.title` (2), `notes.create.title`.
  This is the Q2 question (when does gold keep an optional key); not a value-shaping problem.
- **Model paraphrases at a different length (about 9):** notes content far longer than the gold title-like text, email bodies,
  an SMS that is too short ("Giờ đón đoàn ở ga nhé" vs "Chín rưỡi sáng nay anh đón đoàn ở ga Đà Nẵng, hẹn gặp ở ga nhé.").
  No deterministic rule: the right wording depends on the scenario.
- **Entity or ASR slips (3):** "gọi anh Lộc" vs "gọi ông Nathan Reed", "Kiểm tra ra nhà cửa" vs "Kiểm tra lại nhà cửa ...".
- **Missing because of the deadline (2).**

## Rules tried (offline replay on the saved baseline predictions, rescored with `codes/evaluation/matching.py`)

Because a post-processing rule changes only the final argument and `reminders.create` results do not depend on its text, a replay
equals a rerun apart from timing noise.

| Rule | Pool check | Validation replay |
|---|---|---|
| Strip a leading command stem (nhắc/nhớ [pronoun], thêm/tạo việc) from `reminders.create.content`, `tasks.add.title` | changes **0 of 121** gold values | 4 samples touched, **1 call fixed, none broken: +0.17 points** |
| Strip time/deadline phrases from the same keys | changes 0 of 121 gold values | touches nothing (the model does not emit them) |
| Snap the value to the best-matching span of the request text | n/a | **negative**: -0.42 (threshold 0.4 and 0.5), -0.17 (0.6), 0 (0.7). Rejected; no threshold chosen on validation |

## What was built (opt-in, off by default)

- `codes/agent/free_text_policy.py` and `configs/free_text_policy_v1.json`: the stem rule, keys per tool in the config.
  The controller keeps the model's own action if the edited one fails `env.validate` (same as the argument policy); trace event `free_text_policy`.
- `runner.run_sample(..., free_text_policy=...)` and `benchmark --free-text-policy <file>` (hash recorded in the run manifest).
  **Not wired** into `release_config.py`, `predict.py`, `docker_predict.py` or `configs/release_agent_v1.json`; minhnk7 decides after the combined run (F).
- `tests/test_free_text_policy.py` (stem cases, no-op cases, pool gold untouched, runner behaviour, invalid-edit fallback).

## Result of the 200-case A/B run

`reports/policy-ab-v1/wsl3060-free-text-v1` (same machine, same kernel profile, same flags as the baseline, plus
`--free-text-policy configs/free_text_policy_v1.json`), compared sample by sample with `wsl3060-release-baseline`:

| | Baseline | With the policy |
|---|---:|---:|
| Local score | 38.79 | **39.95** |
| State matches / fully correct | 98 / 59 | 100 / 61 |
| Stops: finish / deadline / clarification | 139 / 43 / 18 | 143 / 39 / 18 |

Only 3 of the 200 samples have a different score:

| Sample | Score change | Policy fired? | Why |
|---|---:|---|---|
| train_0614 | +0.33 | **yes** | "Nhắc Anh Nam qua lấy cuốn ..." became "Nam qua lấy cuốn ...", which now matches the gold call |
| train_0211 | +1.00 | no | deadline in both runs; the 28 s cut fell at a different step (timing noise) |
| train_0389 | +1.00 | no | same |

The policy fired on exactly four samples (train_0614, 0747, 0829, 1094), as the offline replay predicted. Its own effect is **+0.17
points**, equal to the replay. The other +1.0 of the headline difference is run-to-run noise from deadline-truncated samples on the
RTX 3060 (the same kernel profile does not make two runs identical when a sample is cut by the clock). Rule for the next A/B runs:
**a total difference of about 1 point on this machine is not evidence**; attribute changes per sample (check which samples changed
and whether the flag fired on them), as `OPEN_WORK_DIVISION.md` already says for prompt edits.

## Verdict

Free-text errors are mostly paraphrase differences, which no deterministic rule fixes. The safe rule above is worth about
+0.2 points (one call) and is within noise of a 200-case run, so it is a tidy-up, not a lever. The remaining value in this
area is Q2 (the 4 extra optional keys) and, if anything, a scenario-level prompt example, which carries the usual +-0.7 prompt noise.
