# Number/time parser on gold text (no ASR)

- request clips checked: 1210
- numeric or time arguments in the gold calls: 637
- derivable from the gold transcript by the parser (the ceiling): 47.6% (303/637)

| Kind | Targets | Baseline reader top-1 | Module top-1 | False fixes (baseline right, module changed it) |
|---|---:|---:|---:|---:|
| all | 303 | 85.8% (260/303) | 97.4% (295/303) | 0.0% (0/260) |
| number | 135 | 97.8% (132/135) | 100.0% (135/135) | 0.0% (0/132) |
| time | 168 | 76.2% (128/168) | 95.2% (160/168) | 0.0% (0/128) |
