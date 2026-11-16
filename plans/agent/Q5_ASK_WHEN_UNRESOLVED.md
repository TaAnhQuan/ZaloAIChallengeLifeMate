# Q5: Ask instead of guessing when the referent is unresolved (plan, Nov 16, 2026)

Status: plan only, nothing implemented. Written for the agent workstream (owner of scoring/validation = the user; agent files = minhnk7).

## Why

On the best run so far (`wsl3060-prefix-cache`, 40.55) **16 samples lose 8.0 points as `missed_clarification`**: the gold ends with
`sys.ask_missing_info(tool_name, params)` and the agent called a tool instead (plus 9 samples / 4.5 points of the opposite error,
`unneeded_clarification`, so a rule that asks too much costs as much as it gains).

What the agent did in the 16 (trace review, `reports/policy-ab-v1/wsl3060-prefix-cache`):

| Agent behaviour | Samples | Examples |
|---|---|---|
| Right tool, picked a row or value the request does not justify (mostly from a **one-row** lookup, or a made-up ID) | 9 | `train_1223` "đổi luôn" -> reward `rw_02_1`; `train_1296`, `1751` "cái máy" -> appliance from a 1-row list; `1611` -> `mail_5147`; `1437` -> a phone number never seen |
| Different tool (ASR damaged the request) | 5 | `train_1630` "quán mì Quảng" -> topup; `1080` "gọi điện" -> chat message |
| Invented a parameter value | 2 | `train_1605` VND -> VND; `train_0984` rooms |

About 5 of the 16 are not reachable (ASR destroyed the phrase), so the realistic ceiling is about 8-11 samples = roughly **+1 to +2 points**.

## What the pool says (training pool only, `splits/train_ids.json`, 1,310 records)

- 182 records (14%) contain an ask; 133 follow other calls, 49 are the only call.
- Ask share per ID-write tool is high only for the **contact tools**: `phone.call` 54% (35 asks / 30 acts), `ewallet.transfer` 38%, `sms.send` 26%.
  Every other tool is below 20% (`chat_ott.send_message` 6%, `subscriptions.cancel` 13%, `bike_rental.reserve` 9%, `home_security.acknowledge_alert` 19%) and most
  missed-clarification tools (`appliances.stop`, `email.archive`, `loyalty.redeem`, `news.save`, `medication.remove`) have only 3-4 asks in the whole pool.
- Consequence: **a plain per-tool ask rate cannot work except for the contact tools, and those are already covered** by `clarification_policy_v1_1`
  (ask after an ambiguous `contacts.search`; 59 of 64 pool cases) - only 3 of the 16 misses are contact cases and the policy did not fire in any of them
  (no search in `1437`, wrong tool in `1080`, ASR-damaged names searched in `1595`).
- So the signal has to be the **request**, not the tool: does the request name the thing the ID must point to?

## Design (opt-in, off by default, same style as Q4)

1. **Referent test** (`codes/agent/ask_policy.py`, reuse `id_selection.score_rows` / `IdSelector.observe`): when the model proposes an ID-write, compare the request
   text with the rows it has seen. "Unresolved" = no row has a name/title/merchant token, amount, date or superlative cue in common with the request
   (max score below `MIN_SCORE`) **and** the chosen ID was not named by the request. A one-row list is not evidence of a match.
2. **Per-tool gate learned from the pool** (`codes/evaluation/ask_policy_build.py`, 5-fold cross-fitting like `id_selection_build.py`): enable a tool only if,
   held out, "unresolved" precedes a gold ask with precision >= 0.9 and fires on <= 5% of gold acts. Expect few tools to pass; the contact tools
   are excluded (they have their own policy). If the gate admits less than about 5 samples of the validation misses, stop (no-go).
3. **Controller action**: `CONTROLLER_FEEDBACK {"error":"referent_unresolved","tool":...,"missing":[param],"message":"ask with sys.ask_missing_info"}`, once per
   tool per sample, in `audit` mode first (trace event only), then `feedback`. The model still makes the ask call itself; the controller never writes
   `tool_calls` (hard rule). Hook next to `clarify.check` in `codes/agent/runner.py`.
4. Flags: `--ask-policy FILE`, `--ask-mode off|audit|feedback`; manifest sha256 of the file; `ask_policy.py` added to the source-hash list.
   `release_agent_v1.json` untouched (only minhnk7).

## Steps

1. **Offline go/no-go, no GPU (about 2 h):** `codes/evaluation/ask_policy_eval.py` replays the gold sequences from `label.tool_results` (no ToolEnv needed, as in
   `id_selection_eval.py`) and reports per tool: asks caught (coverage), false alarms on gold acts, cross-fitted. Then run the rule over the 16 baseline misses and the 9
   unneeded-clarification samples with ASR text: how many of the 16 would fire, how many of the 9 would be hurt, how many currently-correct acts would be flagged.
   **Go only if** it catches at least 5 of the 16 and flags no currently-correct validation sample.
2. Implement `ask_policy.py`, the build script, the config, the runner/benchmark wiring; unit tests (`tests/test_ask_policy.py`): referent test, one-row trap,
   gate, one feedback per tool, off = unchanged behaviour, pool gold acts never flagged (skip when data absent).
3. A/B on the RTX 3060, same machine and kernel profile, **on top of `--prefix-cache`** (baseline for this test = `wsl3060-prefix-cache`, 40.55): run 1 `audit`
   (should change nothing and log what would fire), run 2 `feedback`. Per-sample attribution (fired vs changed score); deadline noise is about +-1 point.
4. Record the result table and verdict in this file; hand minhnk7 the flags only if the gain is attributable and no correct sample was hurt.

## Risks

- **Over-asking:** `unneeded_clarification` already costs 4.5 points; one wrong feedback turns a correct act into a 0. Hence the pool gate, audit first, one retry.
- **ASR damage** hides the referent words, so "unresolved" can fire on a request that was fine in the audio. The gate is cross-fitted on gold text, not ASR text - check
  the false-alarm rate on ASR text separately in step 1.
- **Feedback turns cost latency** (about 1-3 s with the prefix cache); watch deadline stops (13-20 at present).
- **Low ceiling:** +1 to +2 points at best, and Q4 (similar mechanism) gave +0.06. Step 1 exists so that we do not spend a GPU run on a rule that cannot fire.

## Step 1 result (Nov 16, 2026): NO-GO, rule not built

Tool: `codes/evaluation/ask_policy_eval.py` (new; no GPU; replays gold sequences, `python -B -m codes.evaluation.ask_policy_eval --split pool|val`).
For each gold ask and each gold ID-write call it classifies the state at that point: `no_rows` (nothing listed earlier), `matched` (a listed row shares a cue
with the request: name, amount, date, superlative) or `unresolved` (rows listed, none match).

| Training pool (gold text) | no_rows | matched | unresolved |
|---|---|---|---|
| gold **ask** | 54 | 73 | 55 |
| gold **act** (ID-write) | 233 | 618 | 154 |

- "Unresolved" is a gold ask in only 55 of 209 cases (26% precision), far below the 0.9 gate. 73 of the 182 asks happen when a listed row *does* match the request
  (e.g. two contacts with the same name), so matching is not the discriminator.
- The only tool where "unresolved" is a good signal is `phone.call` (27 asks vs 2 acts); that is the contact-ambiguity case already handled by
  `clarification_policy_v1_1`. Elsewhere: `chat_ott.send_message` 2 asks vs 19 acts, `subscriptions.cancel` 2 vs 4, `bike_rental.reserve` 2 vs 5,
  `library.reserve` 1 vs 1, `appliances.stop` 1 vs 0. No other tool reaches the gate.
- Validation (ASR text, gold sequences): of the 16 missed clarifications the gold ask is `no_rows` in 9 (nothing was listed, so there is nothing to test),
  `matched` in 4 and `unresolved` in only 3 (`train_1169`, `1408`, `1595`). The plan's go criterion was at least 5 of 16 caught; the rule would catch 3 and also
  flag 29 gold acts on validation, 2 of them in samples that are fully correct today (`train_0285` `smart_home.light_set`, `train_1074` `reminders.complete`).

**Verdict: stop here.** The signal cannot separate asks from acts outside the contact tools, and in 9 of the 16 misses the asks come with no lookup at all, so a
"referent versus listed rows" test has no input. No GPU run was spent and no agent code was changed. What would be needed instead is a model-side decision
(few-shot examples of asks for these tools, or a different prompt rule), not a controller check; the ask-when-ambiguous prompt rule tried earlier gave no gain (39.73 vs 40.45).

See also [`Q6_EXCLUSION_CHECK.md`](Q6_EXCLUSION_CHECK.md): the next experiment, from the trace review of the extra-write and missing-call samples.
