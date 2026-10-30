# Data-exploration plan

Status as of 2026-10-29. This file is a guide: you write every cell yourself in `data_explore.ipynb`.

**Worked example.** `data_explore_steps.ipynb` (same folder) implements all 11 steps on the real data, runs top to bottom in about a minute, and ends with a findings table. It is a **reference only**: your own notebook is not changed. Use it to compare your results and to see one way of writing each step.

**Why this plan exists.** A senior's review said the notebook describes the **inputs** well but does not yet explain the **mapping from request to scored output**: where each argument value comes from, why a request gets `[]` or an ask, what replay and scoring really do, and which features predict the label. The 11 steps below close those gaps.

**One numbering scheme.** Everything is called **Step N**. The table in 1.2 maps each step to the senior's item number and to the notebook section where the new cells go.

---

## 1. Where things stand

### 1.1 Done: the base notebook (sections 1-18, 135 cells)

| Section | What it covers | Gap the senior pointed at |
|---|---|---|
| 1-3 | Load records, tidy tables (`samples`, `apps`, `turns`), merged table | none |
| 4 | City, apps per sample, tools per sample, app frequency (public_test) | none |
| 5-6 | Tools table, fixed-set check, tools per app, app co-occurrence (lift) | none |
| 7 | Train labels: categories, calls per sample, top tools, installed vs. used, tool bigrams | `no call` and ask cases are counted but not explained |
| 8 | Train vs. public_test: apps and tools in one split only, app frequency, distributions | does not count how many test samples are affected (Step 8) |
| 9 | Request text: length, examples by category, intent keywords (9.4, tables and plots), length vs. calls | only 10 ask examples read (Step 5) |
| 10 | Audio: files, format, duration, words per second | not split by city or category (Step 9) |
| 11 | History: with/without history, 15 samples read, reuse heuristic, pronouns, last tool vs. first label tool, test comparison | does not look at the previous assistant turn (Step 6) |
| 12 | Time and location: date range, hour, weekday, time words, date check, location, city vs. address | none |
| 13 | Catalog: tools table, lookups, how often the label looks up first | `n_fuzzy` computed but never analysed (Step 3) |
| 14 | State: helpers, size per app, what writes change, write apps vs. `final_state` | 20 mismatches not yet explained (Step 1) |
| 15 | Arguments: empty args, type of each value, ids found in the state | only the **type** of a value, not its **source** (Step 2) |
| 16 | Data quality: duplicates, missing files, uninstalled tools | clean, nothing left to do |
| 17 | Relationships: city by category, apps by calls, 4-column correlation | too thin (Step 7) |
| 18 | Findings | empty template (Step 11) |

### 1.2 Still to do: the 11 steps

| Step | What | Senior's item | Where in your notebook | Size | Status in `data_explore.ipynb` | Worked example (`data_explore_steps.ipynb`) |
|---|---|---|---|---|---|---|
| 0 | Housekeeping and shared helpers | - | before section 7 | S | **Partly done**: imports are consolidated; `calls` is still built twice (cells 39 and 45); no `DATA` constant and no `n_results` | Step 0 |
| 1 | Gold replay and read cost | 3 | new 14.5 | S | Not started | Step 1 |
| 2 | Argument provenance | 1 | new 15.4 | L | Not started | Step 2 |
| 3 | Fuzzy vs. exact arguments | 4 | extend 13.1 and 15 | M | Not started | Step 3 |
| 4 | Out-of-scope (`no call`) cases | 2 | new 9.6 | M | Not started | Step 4 |
| 5 | What asks contain, and state ambiguity | 6 and 5 | extend 9.5, new 14.6 | M | Not started | Step 5 |
| 6 | History and the previous assistant turn | 8 | extend 11 | M | Not started | Step 6 |
| 7 | Feature-to-label association | 7 | replace 17 | M | Not started | Step 7 |
| 8 | Public-test exposure | 11 | extend 8.1 | S | Not started | Step 8 |
| 9 | Audio by city and category | 9 | extend 10.3 | S | Not started | Step 9 |
| 10 | Templates and paraphrases | 10 | new 9.7 | M | Not started | Step 10 |
| 11 | Findings table and report outline | - | replace 18 | S | Not started | Step 11 |

### 1.3 Loose ends, and what the worked example found

- **20 train samples where the write apps differ from the apps in `final_state`.** In 19, `bill_payment.pay` also changes `ewallet` (a payment moves wallet money). In the 20th, a `chat_ott.send_message` write leaves no trace in the compared state. Step 1.
- **One sampled id argument (`chat_6142` in `train_1696`) is not in the initial state.** Unresolved; it is probably created by an earlier step. Step 2.
- **17 asks come right after `alarm.create`.** The pattern is "alarm and transfer money to a contact": the alarm is created, then `ewallet.transfer` is asked for its missing `amount`. Step 5.
- **One duplicated request text in train.** Step 11 (data quality line).
- **Conditional requests are labelled inconsistently** ("if it rains ... otherwise nothing": `[]` in some samples, only the weather read in others). New, see Step 4 of the example; worth asking the organizers.

---

## 2. How to work through it

1. Go in the order of the table: cheap steps that others depend on come first (Step 0, then Step 1, then Step 2).
2. Each step has **Goal, Where, Do, Done when**. A step is finished when its "Done when" line is true.
3. Run each cell and read the output before moving on. Add a markdown cell with one or two sentences of findings after each step; Step 11 collects them.
4. Run All from a fresh kernel after every step (the `deep_learning` environment). If a cell fails or an output looks odd, send me the traceback or the output.

Dependencies: Step 3 needs Step 2. Step 6 needs Step 2. Step 4 needs `keywords` from 9.4. Everything needs Step 0.

---

## 3. The steps

### Step 0: Housekeeping and shared helpers (S)

**Goal.** One clean base for the new cells.

**Where.** Between the imports and section 7.

**Do.**
- Add `DATA = Path("data")` after the imports (the notebook assumes the working directory is `ZaloAIChallenge/`).
- Keep one `calls` table (the one with `kind`, cell 45) and delete the first one (cell 39). Move the setup (7.2: builders, catalog `kind`, `calls`, `category`) above the label analysis (7.1, 7.3).
- Move `load_state`, `n_records`, `installed_tools` and `by_id_train = {r["id"]: r for r in train}` up to the end of 7.2, because the new 9.x cells need them before section 14.
- Add:
  ```python
  def n_results(res):
      """size of the first list in a tool result (contacts, events, ...); None if the result has no list"""
      for v in (res or {}).values():
          if isinstance(v, list):
              return len(v)
      return None
  ```
- The two splits ship different `zaic_tools` packages with the same name. Import only the train one, and never both in one kernel.

**Done when.** Run All from a fresh kernel has no errors and the sections read top to bottom.

### Step 1: Gold replay and read cost (S) — senior's item 3

**Goal.** Do all gold calls run, does replay reproduce the gold state, and what is lost if the agent skips `read` calls?

**Where.** New 14.5.

**Sketch.**
```python
import sys
sys.path.insert(0, "data/train")
from zaic_tools import ToolEnv, state_hash

def replay(r, drop=()):
    env = ToolEnv("train", r["id"], root="data")
    res = [env.call(c["name"], c["arguments"]) for c in r["label"]["tool_calls"]
           if kind.get(c["name"]) not in drop]
    return env, res

def expected_hash(r):
    init = load_state("train", r["id"])
    return state_hash({**{k: v for k, v in init.items() if k != "_meta"}, **r["label"]["final_state"]})

out = []
for r in train:
    env, res = replay(r)
    env_w, _ = replay(r, drop={"read"})
    cs = r["label"]["tool_calls"]
    out.append({"id": r["id"], "n_calls": len(cs),
                "n_read": sum(kind.get(c["name"]) == "read" for c in cs),
                "all_ok": all(x.get("ok") for x in res),
                "results_equal": res == r["label"]["tool_results"],
                "hash_ok": env.get_state_hash() == expected_hash(r),
                "hash_ok_no_reads": env_w.get_state_hash() == expected_hash(r)})
rep = pd.DataFrame(out)
rep[["all_ok", "results_equal", "hash_ok", "hash_ok_no_reads"]].mean()
```
Read cost, as an **estimate** (the real call-matching rule is not in the repo): skipping reads gives precision 1 and recall `(n - n_read) / n`.
```python
p, rc = 1.0, (rep["n_calls"] - rep["n_read"]) / rep["n_calls"].where(rep["n_calls"] > 0)
rep["f1_no_reads"] = 2 * p * rc / (p + rc)
rep["f1_no_reads"].mean(), (rep["n_read"] > 0).mean()
```

**Do also.** Explain the 20 samples where write apps differ from `final_state` (loose end above): which write calls change another app's state?

**Read it as.** `hash_ok_no_reads` near 1 means reads do not change the state, so pruning them costs F1 only. Reads are still needed to find ids; Step 2 shows how many arguments come from earlier results.

**Done when.** `all_ok`, `results_equal` and `hash_ok` are all 1.0 (otherwise list the ids: a mismatch is a gold-data bug to report), the F1 cost of skipping reads is one number, and the 20 mismatches have an explanation.

### Step 2: Argument provenance (L) — senior's item 1

**Goal.** For every argument of every gold call, where does the value come from?

**Where.** New 15.4.

**Sources, in priority order.** `earlier_result` (a lookup), `initial_state`, `history`, `profile_context`, `request_text`, `datetime` (ISO value derived from `current_time` and the request), `enum`, `number_or_bool`, else `unexplained`.

**Sketch.**
```python
from zaic_tools.utils import _fold            # the folding the tools use for free-text matching
ENUMS = {(t["name"], pn) for a in tr_catalog["apps"] for t in a["tools"]
         for pn, pv in t["parameters"].get("properties", {}).items() if "enum" in pv}
PRIORITY = ["earlier_result", "initial_state", "history", "profile_context", "request_text",
            "datetime", "enum", "number_or_bool"]

def flags(r, i, c, key, val):
    s = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
    f = _fold(s)
    has = lambda blob: len(f) >= 3 and f in blob            # short values match everywhere, so skip them
    return {
        "earlier_result": has(_fold(json.dumps(r["label"]["tool_results"][:i], ensure_ascii=False))),
        "initial_state": has(_fold(state_text_of(r["id"]))),
        "history": has(_fold(json.dumps(r["history"], ensure_ascii=False))),
        "profile_context": has(_fold(json.dumps([r["context"]["user_profile"], r["context"]["current_time"]], ensure_ascii=False))),
        "request_text": has(_fold(r["audio_text"])),
        "datetime": isinstance(val, str) and bool(iso.match(val)),      # `iso` is defined in 12.4
        "enum": (c["name"], key) in ENUMS,
        "number_or_bool": isinstance(val, (int, float, bool)),
    }
```
Build `arg_prov` with one row per argument (`id, call_idx, tool, arg, kind, value, fuzzy, <flags>, prov`), where `prov` is the first true flag in `PRIORITY`. Fold each sample's blobs once, not per argument. `state_text_of(sid)` reuses the cache from 15.3.

**Do.**
1. `arg_prov["prov"].value_counts(normalize=True)`.
2. Heatmap of the top 25 tools by provenance (row-normalised).
3. Share of samples that need a lookup, a time resolution, or only text copying.
4. Share of arguments with provenance `history`, by `has_hist`.
5. Check the `chat_6142` loose end.

**Read it as.** The mix shows what the agent must do: look things up (ids), compute (datetimes, amounts), copy from speech (names, queries), or map words to enums.

**Done when.** `unexplained` is under about 5% of the arguments **outside fuzzy text** (fuzzy text such as message bodies is composed by the gold, so it cannot be found anywhere; see Step 3), the number of rows equals the number of arguments in `calls`, and you have read 30 random rows per provenance class to catch false substring matches.

### Step 3: Fuzzy vs. exact arguments (M) — senior's item 4

**Goal.** Which slots must be exactly right (so ASR and extraction must not err) and which are graded approximately?

**Where.** Extend 13.1 (where `n_fuzzy` is computed) and 15.

**Do.**
- Build `FUZZY = {(tool, param)}` from `x-match: fuzzy` and add a `fuzzy` column to `arg_prov`.
- Compare with `zaic_tools.utils.FREE_TEXT_KEYS`: is it the same set of names?
- Slot type per argument: `id`, `enum`, `datetime`, `number`, `bool`, `fuzzy text`, `exact text` (text that is not fuzzy, such as `query` or `device_id`).
- **ASR-critical slots** = exact slots whose provenance is `request_text`, `datetime` or `number_or_bool`. Table by `(tool, arg)` sorted by count.
- For fuzzy arguments: the share of the value's tokens that appear in the request (`zaic_tools.utils._tokens`). Near 1.0 means copying a span is enough; low means the gold paraphrases the request.

**Done when.** One table lists the ASR-critical `(tool, arg)` pairs, and the share of exact vs. fuzzy slots is one number. The "token-F1 above 0.6" threshold stays marked unverified.

### Step 4: Out-of-scope (`no call`) cases (M) — senior's item 2

**Goal.** Why does a request get `[]`? Three candidates: the needed app is not installed, the request is a retraction ("đừng tắt đèn", "thôi khỏi"), or it is chit-chat or unsupported.

**Where.** New 9.6.

**Do.**
1. **Keyword test.** With `keywords(app)` from 9.4, find the app whose keywords match each `no call` request best, and check whether it is installed. Count how many of the 111 point to an uninstalled app.
2. **Rule tags.** A regex for negation (`đừng|thôi|khỏi|không cần|huỷ`) and "no keyword match" for chit-chat. Put the result in a `reason` column.
3. **Read all 111** and correct `reason` by hand. Note surprises, such as a conditional request ("mai mà mưa thì ...") whose gold is `[]`.
4. **Rule router baseline.** Predict `no call` if the best-matching app is not installed, or negation, or no keyword. Confusion matrix against `category == "no call"` over all train, with precision and recall.
5. Check that `ask.tool_name` is always an installed tool.

**Read it as.** App count alone is a weak signal (median 7 installed apps for `no call`, 9 for samples with calls). If the router reaches high precision and recall, a rule is enough; if not, the decision needs the LLM.

**Done when.** All 111 samples have a reason, the counts per reason are known, and the router's precision and recall are reported.

### Step 5: What asks contain, and state ambiguity (M) — senior's items 6 and 5

**Goal.** Do asks come from missing information in the speech, or from ambiguity in the state? Which `tool_name` and `params` do they name, and could the missing value have been found?

**Where.** Extend 9.5 and add 14.6, both from one shared table.

**Sketch.**
```python
ask_rows = []
for r in train:
    cs, res = r["label"]["tool_calls"], r["label"]["tool_results"]
    for i, c in enumerate(cs):
        if c["name"] == "sys.ask_missing_info":
            a = c["arguments"]
            ask_rows.append({"id": r["id"], "ask_tool": a.get("tool_name"),
                             "params": tuple(sorted(a.get("params", []))), "pos": i,
                             "prev_tool": cs[i - 1]["name"] if i else None,
                             "prev_n_results": n_results(res[i - 1]) if i else None})
ask_rows = pd.DataFrame(ask_rows)         # expect 217 rows
```

**Do (9.5).**
- Count `(ask_tool, params)` and check `params` against the tool's `required` and `x-one-of` in the catalog.
- Class of each ask: `first call` (60), `after a search with 0 results`, `after a search with 2+ results` (ambiguity), `after a write` (the 17 after `alarm.create`: read them).
- Could the value have been found? For `contact_id`: how many contacts in the initial state match the name tokens of the request (0, 1, 2+)? For `amount`, `time`, `date`: digits or time words in the request. Otherwise: is it in `user_profile`? Label each ask `truly missing` or `recoverable`.
- Replace "read 10 examples" with 20 per class.

**Do (14.6).** For tools with a `contact_id` parameter (`phone.call`, `sms.send`, `ewallet.transfer`, ...), count the contacts matching the name in the request (`zaic_tools.utils._tokens`, folded). Crosstab `matches in {0, 1, 2+}` against the outcome `{call made, ask}`.

**Done when.** `ask_rows` has 217 rows, each ask has a class and a verdict, and the crosstab shows how often an ask follows 0, 1 or 2+ matches. (From the quick check: 74 of 217 asks follow `contacts.search`, 60 are the first call.)

### Step 6: History and the previous assistant turn (M) — senior's item 8

**Goal.** What role does history play: completing an earlier ask, carrying ids from earlier results, or neither?

**Where.** Extend section 11.

**Context.** Of 1,018 train samples with history, the last assistant turn is a tool turn in 698, text only in 301, and an ask in only 19. So the "completes an ask" role is small; the question is how large the others are.

**Do.**
1. Type of the last assistant turn (`ask`, `tools`, `text only`) against label category and first label tool.
2. For the 19 ask-histories: is the label's first call the asked `tool_name`, and are the asked `params` now filled?
3. For the 698 tool turns: share of label arguments with provenance `history` (from Step 2), by tool.
4. Read 15 of the 301 text-only turns: answers, confirmations, or follow-up questions?
5. Keep 11.6 (tool pairs) and add the share where the label repeats the last history tool.

**Done when.** The findings say which role of history dominates.

### Step 7: Feature-to-label association (M) — senior's item 7

**Goal.** Does any context feature predict the label category or the main app?

**Where.** Replace section 17.

**Targets.** `category` (4 classes) and `main_app` (merge classes under 10 samples into `other`). **Features.** Context (city, `n_apps`, `n_tools`, `n_turns`, `has_hist`, hour, weekday), installed-app indicators (46 binary), text (length, TF-IDF). Do not use `n_calls` or `category` as features (they come from the label).

**Sketch.**
```python
from scipy.stats import chi2_contingency, kruskal
def cramers_v(x, y):
    t = pd.crosstab(x, y); chi2 = chi2_contingency(t, correction=False)[0]
    n = t.values.sum(); r, k = t.shape
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_, k_ = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(k_ - 1, r_ - 1)))
```

**Do.**
- Association: Cramér's V for categorical features, Kruskal-Wallis for numeric ones; one sorted bar chart.
- Predictive check: 5-fold stratified CV with macro-F1 and accuracy for: majority baseline, context only, installed apps only, text only (TF-IDF + logistic regression inside a `Pipeline`, so it is fitted within each fold), and text plus installed.

**Read it as.** Expect context to add little for `category` and installed flags to help `main_app` (the used app must be installed). The gap between "context only" and "text" shows how much the agent depends on understanding the request.

**Done when.** One table of scores per target and one chart of associations.

### Step 8: Public-test exposure (S) — senior's item 11

**Goal.** How many public_test samples involve apps that train never shows?

**Where.** Extend 8.1.

**Do.**
- Table of the 11 unseen apps (`ecommerce, event_tickets, grocery, habit_tracker, pantry, parking, public_transit, recipes, stocks, train_bus_tickets, translator`): tools, kinds, required parameters, number of test samples that install the app (upper bound), number whose history calls it (lower bound), and the closest train app by schema similarity (Jaccard over tool-name words and parameter names).
- Sample-level flags: `has_unseen_installed` (410 of 634) and `history_uses_unseen`.
- Reverse exposure: share of train gold calls and samples that use only apps present in the test catalog (the usable examples for few-shot).
- Read the test-only app code in `data/public_test/zaic_tools/apps/` (for example `grocery.py`, `parking.py`).

**Done when.** The table exists and the findings give a lower and an upper bound for zero-shot samples.

### Step 9: Audio by city and category (S) — senior's item 9

**Goal.** Where is ASR likely to struggle?

**Where.** Extend 10.3.

**Do.**
- Join `tr_audio` and `te_audio` (final requests) with `city`, the name prefix (`Anh/Chị/Em`, as a speaker proxy) and, for train, `category`.
- Box plots of duration and words per second by city, train and test side by side; sample rate and channels by city.
- `kruskal` p-values. City is only a proxy for North, Central and South accents, so say so.
- Listen to the 3 shortest and 3 longest clips per city (`IPython.display.Audio`).

**Done when.** The findings say whether any city differs in duration, speed or format.

### Step 10: Templates and paraphrases (M) — senior's item 10

**Goal.** How well will retrieval-based few-shot work?

**Where.** New 9.7.

**Do.**
1. **Skeleton:** fold the text, replace contact names from the state and digits with placeholders. **Shape:** the ordered tuple of tool names. **Arg shape:** names plus sorted argument keys.
2. **Pareto:** distinct shapes, and how many cover 50%, 80%, 95% of samples.
3. **Paraphrase spread:** distinct skeletons per shape.
4. **Retrieval check:** TF-IDF character n-grams (2-4) on skeletons, leave-one-out nearest neighbour; share with the same shape and the same arg shape, by category and number of calls.
   ```python
   from sklearn.feature_extraction.text import TfidfVectorizer
   from sklearn.neighbors import NearestNeighbors
   X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(skeletons)
   d, idx = NearestNeighbors(n_neighbors=2, metric="cosine").fit(X).kneighbors(X)
   same_shape = (shape.values[idx[:, 1]] == shape.values)
   ```

**Read it as.** High same-shape accuracy means retrieval works; low means shapes are composed, so the LLM has to compose them. 1,544 of 1,545 request texts are distinct, so there are no verbatim templates. This is a train-internal estimate; repeat it on ASR text for public_test later.

**Done when.** The Pareto curve and the nearest-neighbour accuracy are in the findings.

### Step 11: Findings and report outline (S)

**Where.** Replace section 18.

**Do.**
- One table: finding, evidence (section), implication for the agent. Cover labels, provenance, fuzzy vs. exact, out-of-scope, asks, history, associations, exposure, audio, templates, data quality.
- Report outline: task and scoring, data and splits, inputs, labels, arguments, router, asks, history, exposure and risks, audio, appendix.
- Figures to keep: category share, top tools, installed vs. used, provenance heatmap, ASR-critical slots, router confusion, ask classes, exposure table, templates Pareto.

**Done when.** Every step above has at least one line in the table.

---

## 4. Where the worked example differs from the sketches above

Building the example on the real data changed a few details. Prefer these when you write your own cells.

- **Step 2, order of the rules.** Check `enum`, then `bool`, numbers and `datetime`, and only then search strings in the blobs (earlier result, initial state, history, profile, request). Enum words such as `light` also occur inside states and results, and numbers match by accident, so they must be decided first.
- **Step 2, history.** The history's actions are already applied to the state, so a value that came from the history is found in `initial_state` first and `history` stays at 0.7%. Keep a separate flag `also_in_history` (and `also_in_text`) and use it in Step 6.
- **Step 2, `sys.ask_missing_info` arguments** are tool and parameter names, not values. Give them their own class (`ask_arguments`) and leave them out of the shares.
- **Step 3.** Separate `unexplained` by slot type: 331 of the 360 are composed fuzzy text.
- **Step 4.** The keyword-based "best app is not installed" rule is much weaker than expected (precision 0.20). Keep the regex tags (conditional, retraction, chit-chat) separate, because the conditional ones need their own check against the weather in the state. Measure any learned rule with cross-validation.
- **Step 5.** Count a contact as matching when all word tokens of its name occur in the request; if several match by name, keep the ones whose relation words also occur.
- **Step 6.** "Completes the ask" should mean that the asked tool is called **anywhere** in the label, not that it is the first call: the gold usually looks the item up first (`music.list_tracks`, then `music.play`).
- **Step 7.** Use `intent_app` (app of the most frequent call, or of the asked tool for ask-only samples) as the app target. Fit the TF-IDF inside each cross-validation fold.
- **Environment.** The kernel (`deep_learning`) has matplotlib 3.9, so use `tick_labels=` in `boxplot` (older versions use `labels=`).

---

## 5. Checks and assumptions

**Cross-checks that must hold:** replay hash equality 100%; `ask_rows` has 217 rows; `arg_prov` rows equal the argument count in `calls`; `unexplained` provenance outside fuzzy text under about 5% (the example gets 0.7%; with fuzzy text it is 8.7%); all 111 `no call` samples have a reason.

**Reproducibility.** Fix seeds (`random.seed(0)`, `random_state=0`). The notebook kernel has pandas 2.2.3 (the base interpreter has 3.0.2), so avoid version-specific behaviour.

**Assumptions to confirm.**
1. The senior's three scoring statements (`state_hash` is a hard gate, fuzzy slots need token-F1 above 0.6, gold `[]` scores only for an empty submission) are not in the repo. The README only says the state is compared with the gold and F1 is computed on calls. Confirm in the competition rules.
2. Provenance matching is substring based; validate it by reading samples.
3. The F1 cost of skipping reads depends on the unknown call-matching rule; it is an estimate.
4. Only train has gold, so Steps 1-6 and 10 cannot be repeated on public_test.
5. `requirements.txt` was written in UTF-16 earlier; regenerate it with `pip freeze | Out-File -Encoding ascii requirements.txt` and add `scikit-learn` and `scipy`.

---

## 6. Evidence from the read-only checks

| Check | Result | Consequence |
|---|---|---|
| Replay gold calls with the train `zaic_tools` on 150 samples | 150/150 calls ok, results equal `label.tool_results`, state hash equals the hash of `final_state` over the initial state; 0.4 s | Step 1 is cheap (about 4 s for all 1,545) |
| Label categories (train) | 1,217 with calls, 217 ask, 111 no call; 60 ask-only | `no call` is small enough to tag by hand |
| Installed apps by category | median `n_apps`: calls 9, ask 10, no call 7; only 9 of 111 no-call samples have 4 or fewer apps | Step 4: app count alone does not explain `no call` |
| What precedes an ask | 74 of 217 after `contacts.search`, 60 first call, 17 after `alarm.create`, `chat_ott.list_chats` 6, `notes.list` 5 | Step 5 |
| Ask arguments | `{"tool_name": ..., "params": [...]}`; top tools `phone.call` 43, `sms.send` 27, `ewallet.transfer` 21 | Asks are scored like any call, so `tool_name` and `params` must match |
| Last assistant turn in history | 698 tool, 301 text only, 19 ask | Step 6 |
| Request texts | 1,544 distinct of 1,545 | Step 10 |
| Apps in public_test never installed in train | 11 apps; 410 of 634 test samples (65%) install at least one | Step 8: 65% is an upper bound |
| Catalogs | train 46 apps, public_test 36; 40 fuzzy parameters | Step 3 |
| Kernel environment `envs\deep_learning` | pandas 2.2.3, scipy 1.17, scikit-learn 1.8, seaborn 0.13; no `soundfile` or `librosa` | Steps 7 and 10 can use scikit-learn; audio stays on `wave` |
| `zaic_tools.utils` | `canon` drops `_meta`, live apps (`weather`, `gold_price`, `fuel_price`, `lottery`, `exchange_rate`) and free-text keys (`name`, `title`, `content`, `label`, `location`, ...) before hashing; lists of scalars compare as sets | Free-text fields are scored on the call arguments, not on the state |
