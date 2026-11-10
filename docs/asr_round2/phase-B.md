# Phase B: how much can ASR still add?

Ollama `qwen3.5:4b`, constrained JSON, 5 demonstrations, frozen 200 validation cases, local approximate scorer.

| Run | Score /100 | State matches | Strict successes | Mean call F1 | Diff vs 28.51 (95% interval) | better / worse / tied |
|---|---:|---:|---:|---:|---:|---:|
| 28.51 run (reference) | 28.51 | 83 | 38 | 0.402 | +0.00 (+0.00 to +0.00) | 0 / 0 / 200 |
| B1 repeat of the 28.51 run | 28.51 | 83 | 38 | 0.402 | +0.00 (+0.00 to +0.00) | 0 / 0 / 200 |
| B3 P0: canonical style only (control) | 26.83 | 83 | 32 | 0.381 | -1.67 (-5.58 to +2.11) | 15 / 18 / 167 |
| B3 P1: + gold number/time words | 27.67 | 85 | 33 | 0.389 | -0.84 (-4.80 to +3.16) | 17 / 18 / 165 |
| B3 P2: + gold name/text slots | 27.08 | 83 | 33 | 0.386 | -1.43 (-5.41 to +2.49) | 17 / 18 / 165 |
| B3 P3: + gold other words | 29.48 | 90 | 38 | 0.399 | +0.97 (-3.37 to +5.24) | 22 / 17 / 161 |
| B3 P1+P2 | 27.91 | 85 | 34 | 0.394 | -0.60 (-4.65 to +3.45) | 19 / 18 / 163 |
| B3 ALL: gold request text, ASR history | 30.40 | 90 | 41 | 0.410 | +1.89 (-2.70 to +6.34) | 25 / 17 / 158 |
| B2 gold request and history (ceiling) | 35.59 | 100 | 49 | 0.478 | +7.08 (+2.68 to +11.48) | 31 / 10 / 159 |

## Effect of each patch against the P0 control (same canonical text style, nothing patched)

| Patch | Score | Diff vs P0 (95% interval) | better / worse / tied |
|---|---:|---:|---:|
| B3 P1: + gold number/time words | 27.67 | +0.83 (+0.00 to +2.17) | 2 / 0 / 198 |
| B3 P2: + gold name/text slots | 27.08 | +0.24 (-0.13 to +0.76) | 2 / 1 / 197 |
| B3 P3: + gold other words | 29.48 | +2.65 (-1.32 to +6.85) | 20 / 16 / 164 |
| B3 P1+P2 | 27.91 | +1.08 (+0.08 to +2.55) | 4 / 1 / 195 |
| B3 ALL: gold request text, ASR history | 30.40 | +3.57 (-0.66 to +8.12) | 22 / 15 / 163 |

Reading: the canonical style itself costs about 1.7 points (P0 against the 28.51 run), so patch effects are judged against P0. Gold history text is worth more than gold request text: B2 (gold request and history, natural style) against ALL (gold request only, canonical style).

**Gate B1:** gold minus 28.51 = +7.08 points (under 8): ASR modeling is nearly exhausted, so only Phases D, E and G follow.

Repeating the run gave identical results for all 200 cases, so differences in this table are not run-to-run noise (they are still one 200-case sample).
