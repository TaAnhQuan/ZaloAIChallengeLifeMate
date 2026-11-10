# Scores: final-validation

| Clips | n | Raw WER | Normalized WER | CER | Critical-token error | Literal slots exact | Literal slots fuzzy | Number/time spans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| request | 200 | 14.19% | 13.59% | 8.30% | 7.24% (31/428) | 77.03% (57/74) | 91.89% (68/74) | 88.44% (176/199) |
| history | 451 | 11.70% | 11.12% | 6.48% | 6.01% (20/333) | - | - | - |
| all | 651 | 12.92% | 12.34% | 7.39% | 6.70% (51/761) | 77.03% (57/74) | 91.89% (68/74) | 88.44% (176/199) |

## Worst 15 samples (normalized edits)

| Sample | Edits | Words | WER | Critical errors |
|---|---:|---:|---:|---:|
| train_1605 | 25 | 145 | 17.24% | 1/29 |
| train_1151 | 24 | 66 | 36.36% | 0/1 |
| train_1658 | 24 | 127 | 18.90% | 1/5 |
| train_0769 | 23 | 55 | 41.82% | 2/2 |
| train_1748 | 23 | 160 | 14.37% | 1/10 |
| train_1615 | 18 | 127 | 14.17% | 2/19 |
| train_1618 | 18 | 139 | 12.95% | 2/15 |
| train_1130 | 17 | 46 | 36.96% | 0/1 |
| train_0797 | 16 | 42 | 38.10% | 0/0 |
| train_0069 | 15 | 59 | 25.42% | 1/3 |
| train_0091 | 15 | 57 | 26.32% | 0/7 |
| train_0771 | 15 | 40 | 37.50% | 7/7 |
| train_1527 | 15 | 64 | 23.44% | 0/3 |
| train_1575 | 15 | 55 | 27.27% | 0/2 |
| train_1600 | 15 | 148 | 10.14% | 1/17 |

## Literal slots by tool argument (request clips)

| Argument | Slots | Exact | Fuzzy |
|---|---:|---:|---:|
| contacts.search.query | 22 | 81.82% | 100.00% |
| reminders.create.content | 11 | 81.82% | 100.00% |
| news.search.query | 4 | 50.00% | 75.00% |
| gold_price.get_price.type | 3 | 100.00% | 100.00% |
| notes.create.title | 3 | 66.67% | 100.00% |
| maps.get_route.origin | 3 | 100.00% | 100.00% |
| smart_home.get_status.room | 3 | 66.67% | 66.67% |
| video_meeting.create.title | 2 | 100.00% | 100.00% |
| podcast_radio.search.query | 2 | 0.00% | 0.00% |
| maps.get_route.destination | 2 | 50.00% | 50.00% |
| robot_vacuum.start.rooms | 2 | 100.00% | 100.00% |
| maps.save_place.label | 2 | 0.00% | 100.00% |

## 95% intervals (bootstrap over 200 samples, 2000 resamples, seed 0)

| Metric | Estimate | 95% interval |
|---|---:|---:|
| raw_wer | 12.92% | 11.64% to 14.26% |
| norm_wer | 12.34% | 11.01% to 13.72% |
| cer | 7.39% | 6.54% to 8.29% |
| crit_err | 6.70% | 4.36% to 9.42% |
| literal_exact_rate | 77.03% | 67.11% to 86.30% |
| literal_fuzzy_rate | 91.89% | 85.29% to 97.26% |
| span_rate | 88.44% | 83.25% to 93.30% |
