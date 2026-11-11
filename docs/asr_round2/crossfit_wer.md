# Scores: crossfit (3 fold models, each decoding clips it never saw)

| Clips | n | Raw WER | Normalized WER | CER | Critical-token error | Literal slots exact | Literal slots fuzzy | Number/time spans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| request | 1210 | 15.17% | 14.27% | 8.49% | 6.17% (136/2203) | 71.96% (326/453) | 88.52% (401/453) | 90.12% (930/1032) |
| history | 2674 | 14.16% | 13.80% | 8.18% | 6.91% (151/2186) | - | - | - |
| all | 3884 | 14.65% | 14.03% | 8.34% | 6.54% (287/4389) | 71.96% (326/453) | 88.52% (401/453) | 90.12% (930/1032) |

## Worst 15 samples (normalized edits)

| Sample | Edits | Words | WER | Critical errors |
|---|---:|---:|---:|---:|
| train_1353 | 182 | 40 | 455.00% | 1/1 |
| train_1723 | 48 | 134 | 35.82% | 11/18 |
| train_1649 | 40 | 160 | 25.00% | 1/11 |
| train_1700 | 36 | 169 | 21.30% | 2/13 |
| train_1715 | 34 | 158 | 21.52% | 0/11 |
| train_1320 | 33 | 87 | 37.93% | 0/4 |
| train_1689 | 33 | 163 | 20.25% | 0/14 |
| train_1703 | 33 | 126 | 26.19% | 2/18 |
| train_1622 | 31 | 122 | 25.41% | 1/4 |
| train_0774 | 30 | 104 | 28.85% | 0/9 |
| train_0793 | 30 | 84 | 35.71% | 3/9 |
| train_1735 | 30 | 107 | 28.04% | 0/6 |
| train_1002 | 29 | 61 | 47.54% | 1/1 |
| train_1497 | 29 | 39 | 74.36% | 0/0 |
| train_1668 | 29 | 146 | 19.86% | 4/11 |

## Literal slots by tool argument (request clips)

| Argument | Slots | Exact | Fuzzy |
|---|---:|---:|---:|
| contacts.search.query | 156 | 89.10% | 94.23% |
| reminders.create.content | 50 | 70.00% | 86.00% |
| household_chores.assign.assignee | 20 | 80.00% | 90.00% |
| gold_price.get_price.type | 16 | 100.00% | 100.00% |
| notes.create.title | 16 | 68.75% | 93.75% |
| calendar.create_event.title | 15 | 26.67% | 86.67% |
| podcast_radio.search.query | 15 | 73.33% | 86.67% |
| news.search.query | 13 | 53.85% | 84.62% |
| chat_ott.send_message.content | 12 | 50.00% | 91.67% |
| tasks.add.title | 11 | 63.64% | 100.00% |
| robot_vacuum.start.rooms | 9 | 77.78% | 77.78% |
| loyalty.get_points.program | 8 | 50.00% | 62.50% |

## 95% intervals (bootstrap over 1210 samples, 2000 resamples, seed 0)

| Metric | Estimate | 95% interval |
|---|---:|---:|
| raw_wer | 14.65% | 13.90% to 15.55% |
| norm_wer | 14.03% | 13.26% to 14.93% |
| cer | 8.34% | 7.79% to 9.02% |
| crit_err | 6.54% | 5.55% to 7.63% |
| literal_exact_rate | 71.96% | 67.71% to 76.04% |
| literal_fuzzy_rate | 88.52% | 85.19% to 91.54% |
| span_rate | 90.12% | 88.11% to 91.92% |

## Per fold (all clips)

| Fold | Clips | Raw WER | Normalized WER | Critical-token error |
|---|---:|---:|---:|---:|
| 0 | 1294 | 14.70% | 14.05% | 5.67% |
| 1 | 1295 | 14.44% | 13.69% | 5.87% |
| 2 | 1295 | 14.81% | 14.34% | 7.89% |

Each fold model was trained on two thirds of the 1,210 training samples with the run-1 recipe (3 fixed epochs), so these errors are somewhat higher than the full-data model would make on the same clips.
