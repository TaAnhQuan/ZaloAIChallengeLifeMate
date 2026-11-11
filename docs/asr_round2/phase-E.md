# Phase E: agent-side numbers and names

Package `codes/vi_text/` (numbers, names, hints; 71 tests). Thresholds tuned only on the 3,884 cross-fitted training transcripts.

| Target | Baseline top-1 | Module top-1 | False fixes on gold text |
|---|---:|---:|---:|
| numbers and times, cross-fit (303) | 77.6% | 89.8% | 0.0% |
| numbers and times, validation (52) | 84.6% | 94.2% | 0.0% |
| contact names, validation (22; offline upper bound) | 81.8% exact | 95.5% | 0.0% |

Gate E (module beats baseline by at least 3 points) passes for numbers/times. Names use candidate lists from `ToolEnv.get_state()` on train (offline only), so that figure is an upper bound; the name module is not wired because the test-time candidate lists would need extra tool calls, which count as submitted calls.
Number hints (`--number-hints`, off by default) were run end to end once: 29.89 vs 28.51, +1.38 (95% +0.05 to +3.12), 4 better / 1 worse.
