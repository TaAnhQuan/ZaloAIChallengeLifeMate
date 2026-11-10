# Argument recoverability: validation (decoded in Phase 1; thresholds frozen from cross-fit)

Gold text and gold calls are used for scoring only. Name candidates come from `ToolEnv.get_state()` on the train split (offline upper bound).

## Number and time arguments (derivable from speech by the parser)

| Kind | Targets | Baseline any | Baseline top-1 | Module any | Module top-1 | False fixes on gold text |
|---|---:|---:|---:|---:|---:|---:|
| all | 52 | 84.6% (44/52) | 84.6% (44/52) | 94.2% (49/52) | 94.2% (49/52) | 0.0% (0/45) |
| number | 24 | 87.5% (21/24) | 87.5% (21/24) | 95.8% (23/24) | 95.8% (23/24) | 0.0% (0/21) |
| time | 28 | 82.1% (23/28) | 82.1% (23/28) | 92.9% (26/28) | 92.9% (26/28) | 0.0% (0/24) |

## Contact names (`contacts.search.query`), thresholds {'hi': 0.6, 'lo': 0.4, 'margin': 0.0}

| Slots | Gold name in the contact list | ASR span already exact | Module top-1 correct | Module says use_top | use_top correct | use_top wrong | Final correct (use_top replaces the span) | False fixes on gold names |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22 | 100.0% (22/22) | 81.8% (18/22) | 95.5% (21/22) | 22 | 21 | 1 | 95.5% (21/22) | 0.0% (0/22) |
